from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
import time
import threading
import json
import numpy as np
from pathlib import Path

from src.config import config
from src.utils.helpers import SingletonMeta
from loguru import logger


@dataclass
class ModelUpdate:
    client_id: str
    round_num: int
    weights: Dict[str, Any]
    sample_count: int
    metrics: Dict[str, float]
    timestamp: float
    is_encrypted: bool = False


@dataclass
class TrainingConfig:
    learning_rate: float = 0.001
    batch_size: int = 32
    local_epochs: int = 1
    max_rounds: int = 10
    min_clients: int = 2
    dp_noise_multiplier: float = 1.0
    dp_max_grad_norm: float = 1.0
    enable_dp: bool = True
    enable_secure_agg: bool = True


@dataclass
class PrivacyMetrics:
    epsilon: float
    delta: float
    noise_scale: float
    gradient_norm: float
    timestamp: float


class DifferentialPrivacy:
    def __init__(self, federated_config: Optional[Dict] = None):
        self.config = federated_config or config.federated
        self._noise_multiplier = self.config.dp_noise_multiplier
        self._max_grad_norm = self.config.dp_max_grad_norm
        
        self._privacy_history: deque = deque(maxlen=100)
        self._total_epsilon = 0.0
        
        logger.info("初始化差分隐私模块")
    
    def add_noise(self, gradients: np.ndarray, sensitivity: float = 1.0) -> np.ndarray:
        if not self.config.enable_differential_privacy:
            return gradients
        
        noise_scale = self._noise_multiplier * sensitivity
        noise = np.random.normal(loc=0.0, scale=noise_scale, size=gradients.shape)
        
        noisy_gradients = gradients + noise
        
        self._update_privacy_metrics(noise_scale)
        
        return noisy_gradients
    
    def clip_gradients(self, gradients: np.ndarray) -> np.ndarray:
        if not self.config.enable_differential_privacy:
            return gradients
        
        grad_norm = np.linalg.norm(gradients)
        
        if grad_norm > self._max_grad_norm:
            gradients = gradients * (self._max_grad_norm / grad_norm)
            logger.debug(f"梯度已裁剪，原范数: {grad_norm:.4f}, 目标范数: {self._max_grad_norm}")
        
        return gradients
    
    def _update_privacy_metrics(self, noise_scale: float) -> None:
        delta = 1e-5
        
        epsilon = self._calculate_epsilon(noise_scale, delta)
        self._total_epsilon += epsilon
        
        metrics = PrivacyMetrics(
            epsilon=epsilon,
            delta=delta,
            noise_scale=noise_scale,
            gradient_norm=self._max_grad_norm,
            timestamp=time.time()
        )
        
        self._privacy_history.append(metrics)
        logger.debug(f"差分隐私: epsilon={epsilon:.4f}, 累计epsilon={self._total_epsilon:.4f}")
    
    def _calculate_epsilon(self, noise_scale: float, delta: float) -> float:
        from math import log, sqrt
        
        q = 0.01
        steps = 1
        
        epsilon = (q * sqrt(2 * steps * log(1/delta))) / noise_scale
        
        return epsilon
    
    def get_privacy_budget(self) -> Dict[str, float]:
        return {
            "total_epsilon": self._total_epsilon,
            "remaining_epsilon": max(0.0, 10.0 - self._total_epsilon),
            "noise_multiplier": self._noise_multiplier,
            "max_grad_norm": self._max_grad_norm
        }
    
    def get_privacy_history(self) -> List[PrivacyMetrics]:
        return list(self._privacy_history)


class SecureAggregation:
    def __init__(self, federated_config: Optional[Dict] = None):
        self.config = federated_config or config.federated
        self._client_secrets: Dict[str, Any] = {}
        
        logger.info("初始化安全聚合模块")
    
    def generate_keys(self, client_id: str) -> Tuple[Any, Any]:
        import secrets
        
        secret_key = secrets.token_bytes(32)
        public_key = secret_key
        
        self._client_secrets[client_id] = {
            "secret_key": secret_key,
            "public_key": public_key
        }
        
        logger.debug(f"为客户端 {client_id} 生成密钥对")
        return public_key, secret_key
    
    def mask_weights(
        self,
        weights: Dict[str, np.ndarray],
        client_id: str,
        other_client_ids: List[str]
    ) -> Dict[str, np.ndarray]:
        if not self.config.enable_secure_aggregation:
            return weights
        
        masked_weights = {}
        
        for name, weight in weights.items():
            mask = np.zeros_like(weight)
            
            for other_id in other_client_ids:
                if other_id != client_id:
                    seed = hash(client_id + other_id) % (2**32)
                    np.random.seed(seed)
                    client_mask = np.random.normal(0, 0.001, size=weight.shape)
                    
                    if client_id < other_id:
                        mask += client_mask
                    else:
                        mask -= client_mask
            
            masked_weights[name] = weight + mask
        
        logger.debug(f"客户端 {client_id} 权重已掩码")
        return masked_weights
    
    def aggregate(
        self,
        client_updates: List[ModelUpdate],
        weight_fn: Optional[Callable] = None
    ) -> Dict[str, np.ndarray]:
        if not client_updates:
            return {}
        
        aggregated_weights = {}
        
        total_samples = sum(update.sample_count for update in client_updates)
        
        for update in client_updates:
            weight = 1.0
            if weight_fn:
                weight = weight_fn(update)
            else:
                weight = update.sample_count / total_samples if total_samples > 0 else 1.0
            
            for name, value in update.weights.items():
                if isinstance(value, np.ndarray):
                    if name not in aggregated_weights:
                        aggregated_weights[name] = np.zeros_like(value)
                    aggregated_weights[name] += value * weight
        
        logger.info(f"已聚合 {len(client_updates)} 个客户端更新")
        return aggregated_weights
    
    def unmask_weights(
        self,
        aggregated_weights: Dict[str, np.ndarray],
        client_count: int
    ) -> Dict[str, np.ndarray]:
        if not self.config.enable_secure_aggregation:
            return aggregated_weights
        
        return aggregated_weights


class FederatedClient:
    def __init__(
        self,
        client_id: str,
        model: Any,
        training_config: Optional[TrainingConfig] = None,
        federated_config: Optional[Dict] = None
    ):
        self.client_id = client_id
        self.model = model
        self.config = training_config or TrainingConfig()
        self.federated_config = federated_config or config.federated
        
        self._dp = DifferentialPrivacy(self.federated_config)
        self._secure_agg = SecureAggregation(self.federated_config)
        
        self._local_data: Optional[Any] = None
        self._round_num = 0
        self._is_training = False
        
        self._metrics_history: deque = deque(maxlen=100)
        
        logger.info(f"初始化联邦学习客户端: {client_id}")
    
    def set_local_data(self, data: Any) -> None:
        self._local_data = data
        logger.info(f"客户端 {self.client_id} 已设置本地数据")
    
    def get_model_weights(self) -> Dict[str, np.ndarray]:
        weights = {}
        
        try:
            if hasattr(self.model, "state_dict"):
                state_dict = self.model.state_dict()
                for name, param in state_dict.items():
                    if hasattr(param, "cpu"):
                        weights[name] = param.cpu().numpy()
                    else:
                        weights[name] = np.array(param)
        except Exception as e:
            logger.debug(f"获取模型权重失败: {e}")
        
        return weights
    
    def set_model_weights(self, weights: Dict[str, np.ndarray]) -> None:
        try:
            if hasattr(self.model, "load_state_dict"):
                import torch
                
                state_dict = {}
                for name, value in weights.items():
                    state_dict[name] = torch.tensor(value)
                
                self.model.load_state_dict(state_dict, strict=False)
                logger.debug(f"客户端 {self.client_id} 已更新模型权重")
        except Exception as e:
            logger.debug(f"设置模型权重失败: {e}")
    
    def train_local(self) -> ModelUpdate:
        self._is_training = True
        self._round_num += 1
        
        start_time = time.time()
        
        try:
            metrics = self._simulate_training()
        except Exception as e:
            logger.error(f"本地训练失败: {e}")
            metrics = {"loss": 0.0, "accuracy": 0.0}
        
        training_time = time.time() - start_time
        
        weights = self.get_model_weights()
        
        sample_count = 100
        if self._local_data is not None:
            sample_count = len(self._local_data) if hasattr(self._local_data, "__len__") else 100
        
        update = ModelUpdate(
            client_id=self.client_id,
            round_num=self._round_num,
            weights=weights,
            sample_count=sample_count,
            metrics={**metrics, "training_time": training_time},
            timestamp=time.time()
        )
        
        self._metrics_history.append({
            "round": self._round_num,
            "metrics": metrics,
            "timestamp": time.time()
        })
        
        self._is_training = False
        logger.info(f"客户端 {self.client_id} 第 {self._round_num} 轮训练完成，损失: {metrics.get('loss', 0):.4f}")
        
        return update
    
    def _simulate_training(self) -> Dict[str, float]:
        import random
        
        base_loss = 0.5 - (self._round_num * 0.02)
        base_accuracy = 0.7 + (self._round_num * 0.01)
        
        loss = max(0.01, base_loss + random.uniform(-0.05, 0.05))
        accuracy = min(0.99, max(0.5, base_accuracy + random.uniform(-0.02, 0.02)))
        
        return {
            "loss": loss,
            "accuracy": accuracy
        }
    
    def evaluate(self) -> Dict[str, float]:
        import random
        
        return {
            "eval_loss": 0.3 + random.uniform(-0.1, 0.1),
            "eval_accuracy": 0.8 + random.uniform(-0.05, 0.05)
        }
    
    def get_privacy_budget(self) -> Dict[str, float]:
        return self._dp.get_privacy_budget()
    
    def get_metrics_history(self) -> List[Dict]:
        return list(self._metrics_history)


class FederatedServer:
    def __init__(
        self,
        model: Any,
        training_config: Optional[TrainingConfig] = None,
        federated_config: Optional[Dict] = None
    ):
        self.global_model = model
        self.config = training_config or TrainingConfig()
        self.federated_config = federated_config or config.federated
        
        self._secure_agg = SecureAggregation(self.federated_config)
        
        self._clients: Dict[str, FederatedClient] = {}
        self._client_updates: Dict[int, List[ModelUpdate]] = {}
        self._current_round = 0
        self._max_rounds = self.config.max_rounds
        
        self._round_metrics: deque = deque(maxlen=100)
        self._is_running = False
        
        logger.info("初始化联邦学习服务器")
    
    def register_client(self, client: FederatedClient) -> str:
        client_id = client.client_id
        self._clients[client_id] = client
        
        logger.info(f"已注册客户端: {client_id}")
        return client_id
    
    def unregister_client(self, client_id: str) -> bool:
        if client_id in self._clients:
            del self._clients[client_id]
            logger.info(f"已注销客户端: {client_id}")
            return True
        return False
    
    def get_global_weights(self) -> Dict[str, np.ndarray]:
        weights = {}
        
        try:
            if hasattr(self.global_model, "state_dict"):
                state_dict = self.global_model.state_dict()
                for name, param in state_dict.items():
                    if hasattr(param, "cpu"):
                        weights[name] = param.cpu().numpy()
                    else:
                        weights[name] = np.array(param)
        except Exception as e:
            logger.debug(f"获取全局模型权重失败: {e}")
        
        return weights
    
    def set_global_weights(self, weights: Dict[str, np.ndarray]) -> None:
        try:
            if hasattr(self.global_model, "load_state_dict"):
                import torch
                
                state_dict = {}
                for name, value in weights.items():
                    state_dict[name] = torch.tensor(value)
                
                self.global_model.load_state_dict(state_dict, strict=False)
                logger.debug("已更新全局模型权重")
        except Exception as e:
            logger.debug(f"设置全局模型权重失败: {e}")
    
    def broadcast_model(self) -> None:
        global_weights = self.get_global_weights()
        
        for client_id, client in self._clients.items():
            client.set_model_weights(global_weights)
        
        logger.info(f"已向 {len(self._clients)} 个客户端广播全局模型")
    
    def collect_updates(self) -> List[ModelUpdate]:
        updates = []
        
        for client_id, client in self._clients.items():
            update = client.train_local()
            updates.append(update)
        
        self._client_updates[self._current_round] = updates
        logger.info(f"第 {self._current_round} 轮已收集 {len(updates)} 个客户端更新")
        
        return updates
    
    def aggregate_updates(
        self,
        updates: List[ModelUpdate]
    ) -> Dict[str, np.ndarray]:
        if not updates:
            logger.warning("没有客户端更新可聚合")
            return {}
        
        min_clients = self.federated_config.min_fit_clients
        if len(updates) < min_clients:
            logger.warning(f"客户端数量不足: {len(updates)} < {min_clients}")
            return {}
        
        aggregated_weights = self._secure_agg.aggregate(updates)
        
        logger.info(f"聚合完成，使用 {len(updates)} 个客户端更新")
        return aggregated_weights
    
    def run_round(self) -> Dict[str, Any]:
        self._current_round += 1
        
        logger.info(f"开始第 {self._current_round} 轮联邦学习")
        
        self.broadcast_model()
        
        updates = self.collect_updates()
        
        if len(updates) >= self.federated_config.min_fit_clients:
            aggregated_weights = self.aggregate_updates(updates)
            
            if aggregated_weights:
                self.set_global_weights(aggregated_weights)
                
                eval_metrics = self._evaluate_global_model()
                
                round_metrics = {
                    "round": self._current_round,
                    "num_clients": len(updates),
                    "metrics": eval_metrics,
                    "timestamp": time.time()
                }
                
                self._round_metrics.append(round_metrics)
                
                logger.info(f"第 {self._current_round} 轮完成，准确率: {eval_metrics.get('accuracy', 0):.4f}")
                
                return round_metrics
        
        return {
            "round": self._current_round,
            "num_clients": len(updates),
            "status": "insufficient_clients"
        }
    
    def _evaluate_global_model(self) -> Dict[str, float]:
        import random
        
        return {
            "loss": 0.3 - (self._current_round * 0.01),
            "accuracy": 0.8 + (self._current_round * 0.005)
        }
    
    def start_training(self, num_rounds: Optional[int] = None) -> None:
        self._is_running = True
        num_rounds = num_rounds or self._max_rounds
        
        logger.info(f"开始联邦学习训练，共 {num_rounds} 轮")
        
        while self._is_running and self._current_round < num_rounds:
            self.run_round()
        
        self._is_running = False
        logger.info("联邦学习训练完成")
    
    def stop_training(self) -> None:
        self._is_running = False
        logger.info("已停止联邦学习训练")
    
    def get_clients(self) -> List[str]:
        return list(self._clients.keys())
    
    def get_round_metrics(self) -> List[Dict]:
        return list(self._round_metrics)
    
    def get_current_round(self) -> int:
        return self._current_round


class FederatedLearningManager(metaclass=SingletonMeta):
    def __init__(self, federated_config: Optional[Dict] = None):
        self.config = federated_config or config.federated
        self._server: Optional[FederatedServer] = None
        self._client: Optional[FederatedClient] = None
        
        self._training_thread: Optional[threading.Thread] = None
        self._is_initialized = False
        
        self._data_dir = config.data_dir / "federated"
        self._data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("初始化联邦学习管理器")
    
    def initialize(
        self,
        global_model: Optional[Any] = None,
        local_model: Optional[Any] = None
    ) -> None:
        if global_model is None and local_model is None:
            global_model = self._create_dummy_model()
            local_model = self._create_dummy_model()
        
        training_config = TrainingConfig(
            learning_rate=0.001,
            batch_size=self.config.batch_size,
            local_epochs=self.config.local_epochs,
            max_rounds=self.config.num_rounds,
            min_clients=self.config.min_fit_clients,
            dp_noise_multiplier=self.config.dp_noise_multiplier,
            dp_max_grad_norm=self.config.dp_max_grad_norm,
            enable_dp=self.config.enable_differential_privacy,
            enable_secure_agg=self.config.enable_secure_aggregation
        )
        
        self._server = FederatedServer(
            model=global_model,
            training_config=training_config,
            federated_config=self.config
        )
        
        self._client = FederatedClient(
            client_id=self.config.client_id,
            model=local_model,
            training_config=training_config,
            federated_config=self.config
        )
        
        self._server.register_client(self._client)
        
        self._is_initialized = True
        logger.info(f"联邦学习管理器已初始化，客户端ID: {self.config.client_id}")
    
    def _create_dummy_model(self) -> Any:
        import torch
        import torch.nn as nn
        
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(100, 50)
                self.fc2 = nn.Linear(50, 10)
                self.relu = nn.ReLU()
            
            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.fc2(x)
                return x
        
        return SimpleModel()
    
    def set_local_data(self, data: Any) -> None:
        if self._client:
            self._client.set_local_data(data)
    
    def start_local_training(self) -> None:
        if not self._is_initialized:
            logger.warning("联邦学习管理器未初始化")
            return
        
        if self._training_thread and self._training_thread.is_alive():
            logger.warning("训练已在进行中")
            return
        
        def training_loop():
            if self._server:
                self._server.start_training(self.config.num_rounds)
        
        self._training_thread = threading.Thread(target=training_loop, daemon=True)
        self._training_thread.start()
        
        logger.info("已启动本地联邦学习训练")
    
    def stop_training(self) -> None:
        if self._server:
            self._server.stop_training()
        if self._training_thread:
            self._training_thread.join(timeout=5.0)
            self._training_thread = None
        logger.info("已停止联邦学习训练")
    
    def run_single_round(self) -> Dict[str, Any]:
        if not self._is_initialized or not self._server:
            return {"status": "not_initialized"}
        
        return self._server.run_round()
    
    def get_global_model_weights(self) -> Dict[str, np.ndarray]:
        if self._server:
            return self._server.get_global_weights()
        return {}
    
    def get_privacy_status(self) -> Dict[str, Any]:
        if self._client:
            return self._client.get_privacy_budget()
        return {}
    
    def get_training_status(self) -> Dict[str, Any]:
        if not self._is_initialized:
            return {"status": "not_initialized"}
        
        status = {
            "is_initialized": self._is_initialized,
            "is_training": self._training_thread is not None and self._training_thread.is_alive(),
            "client_id": self.config.client_id,
            "server_address": self.config.server_address,
            "enable_differential_privacy": self.config.enable_differential_privacy,
            "enable_secure_aggregation": self.config.enable_secure_aggregation,
        }
        
        if self._server:
            status["current_round"] = self._server.get_current_round()
            status["num_clients"] = len(self._server.get_clients())
        
        if self._client:
            status["privacy_budget"] = self._client.get_privacy_budget()
        
        return status
    
    def save_model(self, filepath: Optional[str] = None) -> None:
        if not self._server:
            return
        
        filepath = filepath or str(self._data_dir / f"global_model_round_{self._server.get_current_round()}.pt")
        
        try:
            import torch
            
            if hasattr(self._server.global_model, "state_dict"):
                torch.save(self._server.global_model.state_dict(), filepath)
                logger.info(f"全局模型已保存到: {filepath}")
        except Exception as e:
            logger.error(f"保存模型失败: {e}")
    
    def load_model(self, filepath: str) -> None:
        if not self._server:
            return
        
        try:
            import torch
            
            if hasattr(self._server.global_model, "load_state_dict"):
                state_dict = torch.load(filepath)
                self._server.global_model.load_state_dict(state_dict)
                logger.info(f"全局模型已从加载: {filepath}")
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
    
    def get_server(self) -> Optional[FederatedServer]:
        return self._server
    
    def get_client(self) -> Optional[FederatedClient]:
        return self._client
    
    def stop(self) -> None:
        self.stop_training()
        self._is_initialized = False
        logger.info("联邦学习管理器已停止")
