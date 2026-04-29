from typing import Optional, List, Dict, Any, Tuple, Callable, Type
from dataclasses import dataclass
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from src.config import config
from src.utils.helpers import SingletonMeta, timer


@dataclass
class InferenceResult:
    output: Any
    inference_time_ms: float
    model_name: str
    backend: str
    metadata: Dict[str, Any]


@dataclass
class ModelStats:
    model_name: str
    parameter_count: int
    model_size_mb: float
    inference_time_ms: float
    memory_usage_mb: float
    backend: str


class ONNXExporter:
    def __init__(self, edge_config: Optional[Dict] = None):
        self.config = edge_config or config.edge
        self._exported_models: Dict[str, Path] = {}
        
        logger.info("初始化 ONNX 导出器")
    
    @timer
    def export(
        self,
        model: nn.Module,
        dummy_input: torch.Tensor,
        output_path: str,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        opset_version: int = 17
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        input_names = input_names or ["input"]
        output_names = output_names or ["output"]
        
        model.eval()
        
        try:
            torch.onnx.export(
                model,
                dummy_input,
                str(output_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
                export_params=True,
                verbose=False
            )
            
            self._exported_models[model.__class__.__name__] = output_path
            logger.info(f"模型已导出到: {output_path}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"ONNX 导出失败: {e}")
            raise
    
    def get_exported_models(self) -> Dict[str, Path]:
        return self._exported_models.copy()


class ModelQuantizer:
    def __init__(self, edge_config: Optional[Dict] = None):
        self.config = edge_config or config.edge
        
        logger.info("初始化模型量化器")
    
    def quantize_dynamic(
        self,
        model: nn.Module,
        qconfig_spec: Optional[Dict[Type[nn.Module], Any]] = None
    ) -> nn.Module:
        if not self.config.enable_onnx_quantization:
            logger.warning("量化未启用，返回原始模型")
            return model
        
        logger.info("执行动态量化")
        
        try:
            from torch.ao.quantization import get_default_dynamic_qconfig, prepare_dynamic, convert
            
            if qconfig_spec is None:
                qconfig_spec = {
                    nn.Linear: get_default_dynamic_qconfig(),
                    nn.LSTM: get_default_dynamic_qconfig(),
                }
            
            model_prepared = prepare_dynamic(model, qconfig_spec)
            model_quantized = convert(model_prepared)
            
            logger.info("动态量化完成")
            return model_quantized
            
        except Exception as e:
            logger.warning(f"量化失败: {e}，返回原始模型")
            return model
    
    def quantize_static(
        self,
        model: nn.Module,
        calibration_data_loader: Any,
        num_calibration_batches: int = 10
    ) -> nn.Module:
        if not self.config.enable_onnx_quantization:
            return model
        
        logger.info("执行静态量化")
        
        try:
            from torch.ao.quantization import get_default_qconfig, prepare, convert
            
            model.eval()
            
            model.qconfig = get_default_qconfig('x86')
            model_prepared = prepare(model)
            
            with torch.no_grad():
                for i, (data, _) in enumerate(calibration_data_loader):
                    if i >= num_calibration_batches:
                        break
                    model_prepared(data)
            
            model_quantized = convert(model_prepared)
            
            logger.info("静态量化完成")
            return model_quantized
            
        except Exception as e:
            logger.warning(f"静态量化失败: {e}，返回原始模型")
            return model
    
    def quantize_onnx(self, onnx_path: str, output_path: Optional[str] = None) -> str:
        if not self.config.enable_onnx_quantization:
            return onnx_path
        
        output_path = output_path or onnx_path.replace(".onnx", "_quantized.onnx")
        
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            
            quantize_dynamic(
                onnx_path,
                output_path,
                weight_type=QuantType.QUInt8
            )
            
            logger.info(f"ONNX 量化完成: {output_path}")
            return output_path
            
        except ImportError:
            logger.warning("onnxruntime.quantization 不可用")
            return onnx_path
        except Exception as e:
            logger.warning(f"ONNX 量化失败: {e}")
            return onnx_path


class ModelPruner:
    def __init__(self, edge_config: Optional[Dict] = None):
        self.config = edge_config or config.edge
        self._pruning_ratio = self.config.pruning_ratio
        
        logger.info(f"初始化模型剪枝器，剪枝比例: {self._pruning_ratio}")
    
    def prune_global(
        self,
        model: nn.Module,
        pruning_ratio: Optional[float] = None
    ) -> nn.Module:
        if not self.config.enable_pruning:
            logger.warning("剪枝未启用，返回原始模型")
            return model
        
        pruning_ratio = pruning_ratio or self._pruning_ratio
        
        logger.info(f"执行全局剪枝，比例: {pruning_ratio}")
        
        try:
            from torch.nn.utils import prune
            
            parameters_to_prune = []
            for name, module in model.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    parameters_to_prune.append((module, 'weight'))
            
            if not parameters_to_prune:
                logger.warning("没有找到可剪枝的层")
                return model
            
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=pruning_ratio
            )
            
            for module, _ in parameters_to_prune:
                prune.remove(module, 'weight')
            
            logger.info("全局剪枝完成")
            return model
            
        except Exception as e:
            logger.warning(f"剪枝失败: {e}，返回原始模型")
            return model
    
    def prune_layerwise(
        self,
        model: nn.Module,
        layer_ratios: Optional[Dict[str, float]] = None
    ) -> nn.Module:
        if not self.config.enable_pruning:
            return model
        
        layer_ratios = layer_ratios or {}
        
        logger.info("执行逐层剪枝")
        
        try:
            from torch.nn.utils import prune
            
            for name, module in model.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    ratio = layer_ratios.get(name, self._pruning_ratio)
                    
                    if ratio > 0:
                        prune.l1_unstructured(module, name='weight', amount=ratio)
                        prune.remove(module, 'weight')
                        logger.debug(f"层 {name} 已剪枝 {ratio*100}%")
            
            logger.info("逐层剪枝完成")
            return model
            
        except Exception as e:
            logger.warning(f"逐层剪枝失败: {e}")
            return model
    
    def get_model_stats(self, model: nn.Module) -> Dict[str, Any]:
        total_params = 0
        total_nonzero = 0
        
        for name, param in model.named_parameters():
            total_params += param.numel()
            total_nonzero += torch.count_nonzero(param).item()
        
        return {
            "total_parameters": total_params,
            "nonzero_parameters": total_nonzero,
            "sparsity": (total_params - total_nonzero) / total_params if total_params > 0 else 0.0
        }


class KnowledgeDistiller:
    def __init__(self, edge_config: Optional[Dict] = None):
        self.config = edge_config or config.edge
        self._temperature = 3.0
        self._alpha = 0.7
        
        logger.info("初始化知识蒸馏器")
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: Optional[float] = None,
        alpha: Optional[float] = None
    ) -> torch.Tensor:
        temperature = temperature or self._temperature
        alpha = alpha or self._alpha
        
        import torch.nn.functional as F
        
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            F.softmax(teacher_logits / temperature, dim=-1),
            reduction='batchmean'
        ) * (temperature ** 2)
        
        hard_loss = F.cross_entropy(student_logits, labels)
        
        total_loss = alpha * soft_loss + (1 - alpha) * hard_loss
        
        return total_loss
    
    def train_student(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
        train_loader: Any,
        optimizer: torch.optim.Optimizer,
        num_epochs: int = 5,
        device: str = 'cpu'
    ) -> nn.Module:
        if not self.config.enable_knowledge_distillation:
            logger.warning("知识蒸馏未启用")
            return student_model
        
        logger.info("开始知识蒸馏训练")
        
        teacher_model.eval()
        student_model.train()
        
        teacher_model = teacher_model.to(device)
        student_model = student_model.to(device)
        
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0
            
            for batch_idx, (data, labels) in enumerate(train_loader):
                data = data.to(device)
                labels = labels.to(device)
                
                with torch.no_grad():
                    teacher_output = teacher_model(data)
                
                student_output = student_model(data)
                
                loss = self.distillation_loss(
                    student_output,
                    teacher_output,
                    labels
                )
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            logger.info(f"知识蒸馏 Epoch {epoch+1}/{num_epochs}, 平均损失: {avg_loss:.4f}")
        
        logger.info("知识蒸馏训练完成")
        return student_model


class EdgeInferenceEngine(metaclass=SingletonMeta):
    def __init__(self, edge_config: Optional[Dict] = None):
        self.config = edge_config or config.edge
        self._models: Dict[str, Any] = {}
        self._onnx_sessions: Dict[str, Any] = {}
        
        self._exporter = ONNXExporter(self.config)
        self._quantizer = ModelQuantizer(self.config)
        self._pruner = ModelPruner(self.config)
        self._distiller = KnowledgeDistiller(self.config)
        
        self._is_initialized = False
        
        logger.info(f"边缘推理引擎初始化，后端: {self.config.inference_backend}")
    
    def initialize(self) -> None:
        if self._is_initialized:
            return
        
        self._is_initialized = True
        logger.info("边缘推理引擎已初始化")
    
    def load_onnx_model(
        self,
        model_path: str,
        model_name: str,
        use_quantized: bool = True
    ) -> Any:
        if model_name in self._onnx_sessions:
            logger.info(f"模型 {model_name} 已加载")
            return self._onnx_sessions[model_name]
        
        try:
            import onnxruntime as ort
            
            providers = ['CPUExecutionProvider']
            if ort.get_device() == 'GPU' and torch.cuda.is_available():
                providers.insert(0, 'CUDAExecutionProvider')
            
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 2
            sess_options.inter_op_num_threads = 2
            
            session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=providers
            )
            
            self._onnx_sessions[model_name] = session
            logger.info(f"ONNX 模型加载完成: {model_name}")
            
            return session
            
        except ImportError:
            logger.warning("onnxruntime 未安装")
            return None
    
    @timer
    def infer_onnx(
        self,
        model_name: str,
        input_data: Dict[str, np.ndarray],
        output_names: Optional[List[str]] = None
    ) -> InferenceResult:
        import time
        
        start_time = time.perf_counter()
        
        if model_name not in self._onnx_sessions:
            raise ValueError(f"模型 {model_name} 未加载")
        
        session = self._onnx_sessions[model_name]
        
        if output_names is None:
            output_names = [output.name for output in session.get_outputs()]
        
        outputs = session.run(output_names, input_data)
        
        inference_time = (time.perf_counter() - start_time) * 1000
        
        return InferenceResult(
            output=outputs[0] if len(outputs) == 1 else outputs,
            inference_time_ms=inference_time,
            model_name=model_name,
            backend="onnx",
            metadata={
                "input_shapes": {k: v.shape for k, v in input_data.items()},
                "output_names": output_names
            }
        )
    
    @timer
    def infer_torch(
        self,
        model: nn.Module,
        input_tensor: torch.Tensor,
        device: Optional[str] = None
    ) -> InferenceResult:
        import time
        
        start_time = time.perf_counter()
        
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        model.eval()
        model = model.to(device)
        input_tensor = input_tensor.to(device)
        
        with torch.no_grad():
            output = model(input_tensor)
        
        inference_time = (time.perf_counter() - start_time) * 1000
        
        return InferenceResult(
            output=output,
            inference_time_ms=inference_time,
            model_name=model.__class__.__name__,
            backend="torch",
            metadata={
                "input_shape": list(input_tensor.shape),
                "device": device
            }
        )
    
    def optimize_model(
        self,
        model: nn.Module,
        dummy_input: Optional[torch.Tensor] = None,
        output_path: Optional[str] = None,
        do_quantize: bool = True,
        do_prune: bool = True
    ) -> Tuple[nn.Module, Optional[Path]]:
        logger.info("开始模型优化")
        
        optimized_model = model
        
        if do_prune and self.config.enable_pruning:
            optimized_model = self._pruner.prune_global(optimized_model)
        
        if do_quantize and self.config.enable_onnx_quantization:
            optimized_model = self._quantizer.quantize_dynamic(optimized_model)
        
        onnx_path = None
        if dummy_input is not None and self.config.optimize_for_edge:
            if output_path is None:
                output_path = str(config.models_dir / f"{model.__class__.__name__}_optimized.onnx")
            
            onnx_path = self._exporter.export(
                optimized_model,
                dummy_input,
                output_path
            )
            
            if do_quantize:
                quantized_path = self._quantizer.quantize_onnx(str(onnx_path))
                onnx_path = Path(quantized_path)
        
        logger.info("模型优化完成")
        return optimized_model, onnx_path
    
    def get_model_stats(
        self,
        model: nn.Module,
        dummy_input: torch.Tensor
    ) -> ModelStats:
        param_count = sum(p.numel() for p in model.parameters())
        model_size_mb = param_count * 4 / (1024 * 1024)
        
        import time
        
        model.eval()
        with torch.no_grad():
            start = time.perf_counter()
            for _ in range(10):
                _ = model(dummy_input)
            inference_time = (time.perf_counter() - start) * 1000 / 10
        
        memory_usage = 0.0
        if torch.cuda.is_available():
            memory_usage = torch.cuda.memory_allocated() / (1024 * 1024)
        
        return ModelStats(
            model_name=model.__class__.__name__,
            parameter_count=param_count,
            model_size_mb=model_size_mb,
            inference_time_ms=inference_time,
            memory_usage_mb=memory_usage,
            backend="torch"
        )
    
    def get_exporter(self) -> ONNXExporter:
        return self._exporter
    
    def get_quantizer(self) -> ModelQuantizer:
        return self._quantizer
    
    def get_pruner(self) -> ModelPruner:
        return self._pruner
    
    def get_distiller(self) -> KnowledgeDistiller:
        return self._distiller
    
    def release(self) -> None:
        self._onnx_sessions.clear()
        self._models.clear()
        self._is_initialized = False
        logger.info("边缘推理引擎已释放")
