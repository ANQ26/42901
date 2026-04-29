import os
from typing import Optional, List, Dict, Any, Union, Tuple
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger

from src.config import config
from src.utils.helpers import SingletonMeta, timer


@dataclass
class ModelOutput:
    text: str
    confidence: float
    metadata: Dict[str, Any]


class LightweightMultimodalModel(metaclass=SingletonMeta):
    def __init__(self, model_config: Optional[Dict] = None):
        self.model_config = model_config or config.model
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.device = self._get_device()
        self._is_initialized = False
        
        logger.info(f"初始化轻量化多模态模型，设备: {self.device}")
    
    def _get_device(self) -> str:
        if self.model_config.use_cpu:
            return "cpu"
        
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            logger.warning("CUDA/MPS不可用，回退到CPU")
            return "cpu"
    
    @timer
    def load_model(self) -> None:
        if self._is_initialized:
            logger.info("模型已加载，跳过")
            return
        
        logger.info(f"加载模型: {self.model_config.model_name}")
        
        try:
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                AutoProcessor,
                BitsAndBytesConfig,
            )
            from peft import LoraConfig, get_peft_model
            
            bnb_config = None
            if self.model_config.use_quantization:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=(self.model_config.quantization_bits == 4),
                    load_in_8bit=(self.model_config.quantization_bits == 8),
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
                logger.info(f"启用 {self.model_config.quantization_bits}bit 量化")
            
            model_kwargs = {
                "device_map": "auto" if self.device == "cuda" else self.device,
                "trust_remote_code": True,
            }
            
            if bnb_config and self.device == "cuda":
                model_kwargs["quantization_config"] = bnb_config
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_config.model_name,
                **model_kwargs
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_config.model_name,
                trust_remote_code=True
            )
            
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_config.model_name,
                    trust_remote_code=True
                )
            except Exception:
                logger.debug("无processor可用，使用tokenizer")
                self.processor = self.tokenizer
            
            if self.model_config.use_peft:
                lora_config = LoraConfig(
                    r=self.model_config.lora_r,
                    lora_alpha=self.model_config.lora_alpha,
                    lora_dropout=self.model_config.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "v_proj"] if "qwen" in self.model_config.model_name.lower() else None
                )
                
                self.model = get_peft_model(self.model, lora_config)
                logger.info("启用PEFT/LoRA适配器")
                self.model.print_trainable_parameters()
            
            if self.device != "cuda" and self.device != "mps":
                self.model = self.model.to(torch.float32)
            
            self.model.eval()
            self._is_initialized = True
            
            logger.info("模型加载完成")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    @timer
    def generate(
        self,
        prompt: str,
        images: Optional[List] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs
    ) -> ModelOutput:
        if not self._is_initialized:
            self.load_model()
        
        try:
            processed_input = self._process_input(prompt, images)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **processed_input,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=(temperature > 0),
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    **kwargs
                )
            
            generated_text = self.tokenizer.decode(
                outputs[0][processed_input["input_ids"].shape[1]:],
                skip_special_tokens=True
            )
            
            return ModelOutput(
                text=generated_text.strip(),
                confidence=0.95,
                metadata={
                    "model_name": self.model_config.model_name,
                    "temperature": temperature,
                    "max_new_tokens": max_new_tokens
                }
            )
            
        except Exception as e:
            logger.error(f"生成失败: {e}")
            return ModelOutput(
                text="抱歉，我遇到了一些问题，请稍后再试。",
                confidence=0.0,
                metadata={"error": str(e)}
            )
    
    def _process_input(
        self,
        prompt: str,
        images: Optional[List] = None
    ) -> Dict[str, torch.Tensor]:
        if images and self.processor is not None:
            inputs = self.processor(
                text=[prompt],
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.model_config.max_seq_length
            )
        else:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.model_config.max_seq_length
            )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return inputs
    
    def chat(
        self,
        user_message: str,
        history: Optional[List[Tuple[str, str]]] = None,
        images: Optional[List] = None,
        **kwargs
    ) -> ModelOutput:
        history = history or []
        
        full_prompt = self._build_chat_prompt(user_message, history)
        
        output = self.generate(
            prompt=full_prompt,
            images=images,
            **kwargs
        )
        
        return output
    
    def _build_chat_prompt(
        self,
        user_message: str,
        history: List[Tuple[str, str]]
    ) -> str:
        system_prompt = "你是一个亲切、耐心的智能陪护助手，专门为老年人提供陪伴和帮助。你的回答应该简洁、温暖、易于理解。"
        
        prompt_parts = [f"<|system|>\n{system_prompt}"]
        
        for user_msg, assistant_msg in history:
            prompt_parts.append(f"<|user|>\n{user_msg}")
            prompt_parts.append(f"<|assistant|>\n{assistant_msg}")
        
        prompt_parts.append(f"<|user|>\n{user_message}")
        prompt_parts.append("<|assistant|>\n")
        
        return "\n".join(prompt_parts)
    
    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.model = None
            self._is_initialized = False
            logger.info("模型已卸载")
    
    def get_model_stats(self) -> Dict[str, Any]:
        return {
            "is_initialized": self._is_initialized,
            "device": self.device,
            "model_name": self.model_config.model_name,
            "quantization_bits": self.model_config.quantization_bits if self.model_config.use_quantization else None,
            "use_peft": self.model_config.use_peft,
        }
