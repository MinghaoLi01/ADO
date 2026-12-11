"""ADO: alternating noise and decoupled K/V optimization for SDXL-Turbo."""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import time
import inspect
import json
import argparse
from pathlib import Path
from typing import Optional, Union, List, Dict, Any, Tuple, Callable
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from accelerate import Accelerator
from diffusers import AutoPipelineForText2Image
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers.pipelines.stable_diffusion_xl.pipeline_output import StableDiffusionXLPipelineOutput
from yolo_count.models.yolocount import build_yolocount_model_base
from yolo_count.utils.fn import auto_load
import utils

ROOT = Path(__file__).resolve().parent
pipe = None
counting_model = None
original_embedding = None
output_root = ROOT / "results"

def initialize(model, weights, offline):
    global pipe, counting_model, original_embedding
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    counting_model = build_yolocount_model_base()
    counting_model = auto_load(counting_model, str(weights))
    counting_model.eval().to("cuda")
    utils.freeze_params(counting_model.parameters())
    pipe = AutoPipelineForText2Image.from_pretrained(
        model, torch_dtype=torch.float32, local_files_only=offline,
    ).to("cuda")
    utils.freeze_params(pipe.text_encoder_2.parameters())
    original_embedding = pipe.text_encoder.text_model.embeddings.token_embedding

class DualEmbedding(nn.Module):

    def __init__(
        self,
        original_embedding,
        token_id,
    ):
        super().__init__()

        self.original_embedding = original_embedding

        hidden_dim = original_embedding.weight.shape[1]

        self.token_id = token_id

        self.delta_K = nn.Parameter(
            torch.zeros(hidden_dim)
        )

        self.delta_V = nn.Parameter(
            torch.zeros(hidden_dim)
        )

        self.mode = "K"

    @property
    def weight(self):
        return self.original_embedding.weight

    def forward(self, input_ids):

        weight = self.weight.clone()

        if self.mode == "K":
            weight[self.token_id] = (
                weight[self.token_id]
                + self.delta_K
            )

        else:
            weight[self.token_id] = (
                weight[self.token_id]
                + self.delta_V
            )

        return F.embedding(input_ids, weight)

class MyAttnProcessor:
    r"""
    Default processor for performing attention-related computations.
    """
    def __init__(self,encoder_hidden_states_V=None):
        super().__init__()
        self.encoder_hidden_states_V = encoder_hidden_states_V

    def __call__(
        self,
        attn,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        temb: Optional[torch.FloatTensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states

        is_cross = encoder_hidden_states is not None

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        if is_cross and self.encoder_hidden_states_V is not None:
            value = attn.to_v(self.encoder_hidden_states_V)
            key = attn.to_k(encoder_hidden_states)

        else:
            value = attn.to_v(encoder_hidden_states)
            key = attn.to_k(encoder_hidden_states)
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
                 
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

def register_attn_capture(unet,encoder_hidden_states_V=None):
    processors = {}
    for name, proc in unet.attn_processors.items():
        processors[name] = MyAttnProcessor(encoder_hidden_states_V=encoder_hidden_states_V)
    unet.set_attn_processor(processors)
    return 

def reset_attnproc(unet):
    processors = {}
    for name, proc in unet.attn_processors.items():
        processors[name] = AttnProcessor2_0()
    unet.set_attn_processor(processors)
    return

def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps

def train(
    prompt,
    amount,
    clazz,
    seed,
    exp_name = "ADO",

    height = 512,
    width = 512,
    epochs = 50,
    placeholder_token = "some",
    lr = 0.01,
    betas = (0.9, 0.999),
    weight_decay = 1e-2,
    eps = 1e-08,
    early_stopping=20,
    confidence_threshold = 0.0,
    final_img_name = None
    
):
    device = torch.device("cuda")

    class_infer = int(float(amount))
    unet, vae, text_encoder, scheduler, tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.scheduler, pipe.tokenizer
  
    placeholder_token_id = tokenizer.encode(
        placeholder_token,
        add_special_tokens=False
    )[0]

    dual_embedding = DualEmbedding(
        original_embedding,
        placeholder_token_id,
    ).to(device)

    text_encoder.text_model.embeddings.token_embedding = dual_embedding
    train_start = time.time()

    img_dir_path = str(output_root / exp_name / f"{prompt}_{seed}")
    final_img_path = str(output_root / exp_name / "000_final" / f"{final_img_name}.jpg")
    if Path(img_dir_path).exists():
        raise FileExistsError(f"Output already exists: {img_dir_path}. Choose a new --output directory.")
    Path(f"{img_dir_path}/img").mkdir(parents=True, exist_ok=True)
    Path(f"{img_dir_path}/heatmap").mkdir(parents=True, exist_ok=True)
    (output_root / exp_name / "000_final").mkdir(parents=True, exist_ok=True)
    placeholder_token_id = tokenizer.encode(
        placeholder_token,
        add_special_tokens=False
    )[0]

    torch.manual_seed(seed)
    noise = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float32).requires_grad_()

    utils.freeze_params(vae.parameters())
    utils.freeze_params(unet.parameters())
    utils.freeze_params(text_encoder.parameters())

    dual_embedding.delta_K.requires_grad_(True)
    dual_embedding.delta_V.requires_grad_(True)
    optimizer_class = torch.optim.AdamW
    noise_optimizer = optimizer_class(
        [noise],                                
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        eps=eps,
    )

    kv_optimizer = optimizer_class(
        [
            dual_embedding.delta_K,
            dual_embedding.delta_V,
        ],
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        eps=eps,
    )

    criterion = torch.nn.PoissonNLLLoss(log_input=False).cuda()
    accelerator = Accelerator()
    text_encoder.gradient_checkpointing_enable()
    unet.enable_gradient_checkpointing()

    text_encoder, noise_optimizer, kv_optimizer = accelerator.prepare(
        text_encoder, noise_optimizer, kv_optimizer
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    vae.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)
    text_encoder = text_encoder.to(accelerator.device)

    vae.eval()
                                                              
    unet.train()

    loss = 0
    min_loss = 99999

    for epoch in range(epochs):

        with accelerator.accumulate(text_encoder):
            t1 = time.time()
            image = call_pipe(  prompt=prompt, 
                                num_inference_steps=1,
                                output_type="pt",
                                height=height,
                                width=width,
                                latents=noise,
                                guidance_scale=0.0
                                ).images[0]

            image = image.unsqueeze(0).to(device)
            image_ori = image.clone().detach()
            image_50 = F.interpolate(
                image,
                scale_factor=0.50,
                mode='bilinear',
            )
            image_75 = F.interpolate(
                image,
                scale_factor=0.75,
                mode='bilinear',
            )
            text = [[clazz]]

            with torch.cuda.amp.autocast():
                output_ori,_,demo_ori = counting_model.predict(image, text, demonstrate=True)
                output_50,_,demo_50 = counting_model.predict(image_50, text, demonstrate=True)
                output_75,_,demo_75 = counting_model.predict(image_75, text, demonstrate=True)
            loss = criterion(output_ori, torch.HalfTensor([class_infer]).cuda())/3.0 \
                    + criterion(output_50, torch.HalfTensor([class_infer]).cuda())/3.0 \
                    + criterion(output_75, torch.HalfTensor([class_infer]).cuda())/3.0 

            demo_ori.save(f"{img_dir_path}/heatmap/{epoch}_{prompt}_{loss.detach().item()}_100.jpg")
            demo_75.save(f"{img_dir_path}/heatmap/{epoch}_{prompt}_{loss.detach().item()}_075.jpg")
            demo_50.save(f"{img_dir_path}/heatmap/{epoch}_{prompt}_{loss.detach().item()}_050.jpg")
                
            utils.numpy_to_pil(
                image_ori.permute(0, 2, 3, 1).cpu().detach().numpy()
            )[0].save(
                f"{img_dir_path}/img/{epoch}_{prompt}_{loss.detach().item()}.jpg",
                "JPEG",
            )

            accelerator.backward(loss)

            if epoch == 0:
                img_path = f"{img_dir_path}/actual.jpg"
                utils.numpy_to_pil(image_ori.permute(0, 2, 3, 1).cpu().detach().numpy())[0].save(img_path, "JPEG")

            if loss < min_loss:
                min_loss = loss
                current_early_stopping = early_stopping

                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    img_path = f"{img_dir_path}/optimized_{epoch}_{loss.detach().item()}.jpg"                           
                    img_to_save = utils.numpy_to_pil(image_ori.permute(0, 2, 3, 1).cpu().detach().numpy())[0]
                    img_to_save.save(img_path,"JPEG")
                    img_to_save.save(final_img_path,"JPEG")
            else:
                current_early_stopping -= 1

            if epoch % 10>=5:
                noise_optimizer.step()
                noise_optimizer.zero_grad()
                kv_optimizer.zero_grad()
                cos = None
            else:

                g_key = dual_embedding.delta_K.grad
                g_value = dual_embedding.delta_V.grad
                cos = F.cosine_similarity(g_key.flatten().unsqueeze(0),g_value.flatten().unsqueeze(0), dim=1)
                kv_optimizer.step()
                kv_optimizer.zero_grad()
                noise_optimizer.zero_grad()

            with torch.no_grad():
                txt = f"\nOn epoch {epoch} \n"
                txt += f"{prompt} \n"
                txt += f"pred_1.00: {output_ori.item()} \n"
                txt += f"pred_0.75: {output_75.item()} \n"
                txt += f"pred_0.50: {output_50.item()} \n"
                txt += f"Loss: {loss.detach().item()} \n"
                txt += f"Cosine: {cos} \n"
                with open(f"{img_dir_path}/{exp_name}.log", "a") as f:
                    print(txt, file=f)

        if current_early_stopping < 0:
            break
    reset_attnproc(pipe.unet)
    text_encoder.text_model.embeddings.token_embedding = original_embedding
    print(f"End training time: {(time.time() - train_start) / 60} minutes")

def call_pipe(
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 50,
    timesteps: List[int] = None,
    denoising_end: Optional[float] = None,
    guidance_scale: float = 5.0,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    negative_prompt_2: Optional[Union[str, List[str]]] = None,
    num_images_per_prompt: Optional[int] = 1,
    eta: float = 0.0,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    ip_adapter_image = None,
    ip_adapter_image_embeds = None,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    cross_attention_kwargs: Optional[Dict[str, Any]] = None,
    guidance_rescale: float = 0.0,
    original_size: Optional[Tuple[int, int]] = None,
    crops_coords_top_left: Tuple[int, int] = (0, 0),
    target_size: Optional[Tuple[int, int]] = None,
    negative_original_size: Optional[Tuple[int, int]] = None,
    negative_crops_coords_top_left: Tuple[int, int] = (0, 0),
    negative_target_size: Optional[Tuple[int, int]] = None,
    clip_skip: Optional[int] = None,
    callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    **kwargs,
):
    callback = kwargs.pop("callback", None)
    callback_steps = kwargs.pop("callback_steps", None)

    height = height or pipe.default_sample_size * pipe.vae_scale_factor
    width = width or pipe.default_sample_size * pipe.vae_scale_factor

    original_size = original_size or (height, width)
    target_size = target_size or (height, width)

    input_checks = dict(
        prompt=prompt, prompt_2=prompt_2, height=height, width=width,
        callback_steps=callback_steps, negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2, prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        ip_adapter_image=ip_adapter_image,
        ip_adapter_image_embeds=ip_adapter_image_embeds,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
    )
    accepted = inspect.signature(pipe.check_inputs).parameters
    pipe.check_inputs(**{k: v for k, v in input_checks.items() if k in accepted})

    pipe._guidance_scale = guidance_scale
    pipe._guidance_rescale = guidance_rescale
    pipe._clip_skip = clip_skip
    pipe._cross_attention_kwargs = cross_attention_kwargs
    pipe._denoising_end = denoising_end
    pipe._interrupt = False

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = pipe._execution_device

    lora_scale = (
        pipe.cross_attention_kwargs.get("scale", None) if pipe.cross_attention_kwargs is not None else None
    )

    pipe.text_encoder.text_model.embeddings.token_embedding.mode = "K"
    (
        prompt_embeds_K,
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
    ) = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        do_classifier_free_guidance=pipe.do_classifier_free_guidance,
        negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        lora_scale=lora_scale,
        clip_skip=pipe.clip_skip,
    )

    pipe.text_encoder.text_model.embeddings.token_embedding.mode = "V"

    (
        prompt_embeds_V,
        _,
        _,
        _,
    ) = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        do_classifier_free_guidance=pipe.do_classifier_free_guidance,
        negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2,
        lora_scale=lora_scale,
        clip_skip=pipe.clip_skip,
    )
                          
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, timesteps)

    num_channels_latents = pipe.unet.config.in_channels
    latents = pipe.prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds_K.dtype,
        device,
        generator,
        latents,
    )

    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, eta)

    add_text_embeds = pooled_prompt_embeds
    if pipe.text_encoder_2 is None:
        text_encoder_projection_dim = int(pooled_prompt_embeds.shape[-1])
    else:
        text_encoder_projection_dim = pipe.text_encoder_2.config.projection_dim

    add_time_ids = pipe._get_add_time_ids(
        original_size,
        crops_coords_top_left,
        target_size,
        dtype=prompt_embeds_K.dtype,
        text_encoder_projection_dim=text_encoder_projection_dim,
    )
    if negative_original_size is not None and negative_target_size is not None:
        negative_add_time_ids = pipe._get_add_time_ids(
            negative_original_size,
            negative_crops_coords_top_left,
            negative_target_size,
            dtype=prompt_embeds_K.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        )
    else:
        negative_add_time_ids = add_time_ids

    if pipe.do_classifier_free_guidance:

        prompt_embeds_K = torch.cat(
            [negative_prompt_embeds, prompt_embeds_K],
            dim=0
        )

        prompt_embeds_V = torch.cat(
            [negative_prompt_embeds, prompt_embeds_V],
            dim=0
        )

        add_text_embeds = torch.cat(
            [negative_pooled_prompt_embeds, pooled_prompt_embeds],
            dim=0
        )

        add_time_ids = torch.cat(
            [negative_add_time_ids, add_time_ids],
            dim=0
        )

    prompt_embeds_K = prompt_embeds_K.to(device)
    prompt_embeds_V = prompt_embeds_V.to(device)
    add_text_embeds = add_text_embeds.to(device)
    add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)

    num_warmup_steps = max(len(timesteps) - num_inference_steps * pipe.scheduler.order, 0)
    register_attn_capture(pipe.unet,encoder_hidden_states_V=prompt_embeds_V)
                             
    if (
        pipe.denoising_end is not None
        and isinstance(pipe.denoising_end, float)
        and pipe.denoising_end > 0
        and pipe.denoising_end < 1
    ):
        discrete_timestep_cutoff = int(
            round(
                pipe.scheduler.config.num_train_timesteps
                - (pipe.denoising_end * pipe.scheduler.config.num_train_timesteps)
            )
        )
        num_inference_steps = len(list(filter(lambda ts: ts >= discrete_timestep_cutoff, timesteps)))
        timesteps = timesteps[:num_inference_steps]

    timestep_cond = None
    if pipe.unet.config.time_cond_proj_dim is not None:
        guidance_scale_tensor = torch.tensor(pipe.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
        timestep_cond = pipe.get_guidance_scale_embedding(
            guidance_scale_tensor, embedding_dim=pipe.unet.config.time_cond_proj_dim
        ).to(device=device, dtype=latents.dtype)

    pipe._num_timesteps = len(timesteps)
    with pipe.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            if getattr(pipe, "interrupt", False):
                continue

            latent_model_input = torch.cat([latents] * 2) if pipe.do_classifier_free_guidance else latents

            latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

            added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}

            noise_pred = pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds_K,
                timestep_cond=timestep_cond,
                cross_attention_kwargs=pipe.cross_attention_kwargs,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]

            if pipe.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + pipe.guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = pipe.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for k in callback_on_step_end_tensor_inputs:
                    callback_kwargs[k] = locals()[k]
                callback_outputs = callback_on_step_end(pipe, i, t, callback_kwargs)

                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)
                add_text_embeds = callback_outputs.pop("add_text_embeds", add_text_embeds)
                negative_pooled_prompt_embeds = callback_outputs.pop(
                    "negative_pooled_prompt_embeds", negative_pooled_prompt_embeds
                )
                add_time_ids = callback_outputs.pop("add_time_ids", add_time_ids)
                negative_add_time_ids = callback_outputs.pop("negative_add_time_ids", negative_add_time_ids)

            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % pipe.scheduler.order == 0):
                progress_bar.update()
                if callback is not None and i % callback_steps == 0:
                    step_idx = i // getattr(pipe.scheduler, "order", 1)
                    callback(step_idx, t, latents)

    if not output_type == "latent":
                                                                          
        needs_upcasting = pipe.vae.dtype == torch.float16 and pipe.vae.config.force_upcast

        if needs_upcasting:
            pipe.upcast_vae()
            latents = latents.to(next(iter(pipe.vae.post_quant_conv.parameters())).dtype)

        has_latents_mean = hasattr(pipe.vae.config, "latents_mean") and pipe.vae.config.latents_mean is not None
        has_latents_std = hasattr(pipe.vae.config, "latents_std") and pipe.vae.config.latents_std is not None
        if has_latents_mean and has_latents_std:
            latents_mean = (
                torch.tensor(pipe.vae.config.latents_mean).view(1, 4, 1, 1).to(latents.device, latents.dtype)
            )
            latents_std = (
                torch.tensor(pipe.vae.config.latents_std).view(1, 4, 1, 1).to(latents.device, latents.dtype)
            )
            latents = latents * latents_std / pipe.vae.config.scaling_factor + latents_mean
        else:
            latents = latents / pipe.vae.config.scaling_factor

        image = pipe.vae.decode(latents, return_dict=False)[0]

        if needs_upcasting:
            pipe.vae.to(dtype=torch.float16)
    else:
        image = latents

    if not output_type == "latent":
                                      
        if pipe.watermark is not None:
            image = pipe.watermark.apply_watermark(image)

        image = pipe.image_processor.postprocess(image, output_type=output_type)

    pipe.maybe_free_model_hooks()

    if not return_dict:
        return (image,)

    return StableDiffusionXLPipelineOutput(images=image)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["CoCoCount", "CoCoCountLarge"], default="CoCoCount")
    parser.add_argument("--start", type=int, default=0, help="Inclusive zero-based sample index.")
    parser.add_argument("--end", type=int, default=None, help="Exclusive sample index.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--early-stopping", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--model", default="stabilityai/sdxl-turbo")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yolocnt_fsc147_epoch300.pth")
    parser.add_argument("--offline", action="store_true", help="Use cached model assets only.")
    args = parser.parse_args()
    data = json.loads((ROOT / "data" / (args.dataset + ".json")).read_text())
    end = len(data) if args.end is None else args.end
    if not 0 <= args.start < end <= len(data):
        parser.error("Require 0 <= start < end <= dataset size.")
    if args.epochs < 1 or args.lr <= 0 or args.early_stopping < 0:
        parser.error("Epochs and learning rate must be positive; early stopping must be nonnegative.")
    global output_root
    output_root = args.output.resolve() / args.dataset
    initialize(args.model, args.weights.resolve(), args.offline)
    for i in range(args.start, end):
        item = data[i]
        print(f"Processing sample {i + 1}/{len(data)}: {item['prompt']}", flush=True)
        train(item["prompt"], item["int_number"], item["object"], item["seed"],
              exp_name="ADO", epochs=args.epochs, lr=args.lr,
              early_stopping=args.early_stopping,
              final_img_name=f"{i}_{item['prompt']}", placeholder_token=item["number"])

if __name__ == "__main__":
    main()
