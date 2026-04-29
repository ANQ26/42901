from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field
from collections import deque
import time
import threading
import json

from src.config import config
from src.utils.helpers import SingletonMeta
from loguru import logger


@dataclass
class DeviceState:
    device_id: str
    device_name: str
    device_type: str
    state: Dict[str, Any]
    is_online: bool = True
    last_update: float = 0.0


@dataclass
class SceneMode:
    scene_id: str
    scene_name: str
    description: str
    device_states: Dict[str, Dict[str, Any]]
    is_active: bool = False


@dataclass
class ControlCommand:
    command_id: str
    device_id: str
    action: str
    parameters: Dict[str, Any]
    timestamp: float
    status: str = "pending"


class MQTTClient:
    def __init__(self, smart_home_config: Optional[Dict] = None):
        self.config = smart_home_config or config.smart_home
        self._client = None
        self._is_connected = False
        
        self._message_callbacks: Dict[str, List[Callable]] = {}
        self._device_states: Dict[str, DeviceState] = {}
        
        logger.info("初始化 MQTT 客户端")
    
    def connect(self) -> bool:
        try:
            import paho.mqtt.client as mqtt
            
            self._client = mqtt.Client()
            
            self._client.on_connect = self._on_connect
            self._client.on_message = self._on_message
            self._client.on_disconnect = self._on_disconnect
            
            self._client.connect(
                self.config.mqtt_broker,
                self.config.mqtt_port,
                self.config.mqtt_keepalive
            )
            
            self._client.loop_start()
            
            logger.info(f"正在连接 MQTT 服务器: {self.config.mqtt_broker}:{self.config.mqtt_port}")
            return True
            
        except ImportError:
            logger.warning("paho-mqtt 未安装，使用模拟模式")
            self._is_connected = True
            return True
        except Exception as e:
            logger.error(f"MQTT 连接失败: {e}")
            return False
    
    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._is_connected = True
            logger.info("MQTT 连接成功")
            
            self._client.subscribe("smart_home/+/status")
            self._client.subscribe("smart_home/+/response")
        else:
            logger.error(f"MQTT 连接失败，错误码: {rc}")
    
    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        payload = msg.payload.decode('utf-8')
        
        logger.debug(f"收到 MQTT 消息: {topic} = {payload}")
        
        parts = topic.split('/')
        if len(parts) >= 3:
            device_id = parts[1]
            message_type = parts[2]
            
            try:
                data = json.loads(payload)
                
                if message_type == "status" and device_id in self._device_states:
                    self._device_states[device_id].state.update(data)
                    self._device_states[device_id].last_update = time.time()
                
                for callback in self._message_callbacks.get(topic, []):
                    callback(device_id, message_type, data)
                    
            except json.JSONDecodeError:
                logger.warning(f"无效的 JSON 消息: {payload}")
    
    def _on_disconnect(self, client, userdata, rc):
        self._is_connected = False
        logger.warning("MQTT 连接已断开")
    
    def publish(self, topic: str, payload: Dict[str, Any]) -> bool:
        if not self._is_connected:
            logger.warning("MQTT 未连接")
            return False
        
        try:
            message = json.dumps(payload, ensure_ascii=False)
            self._client.publish(topic, message)
            logger.debug(f"发送 MQTT 消息: {topic} = {message}")
            return True
        except Exception as e:
            logger.error(f"MQTT 发布失败: {e}")
            return False
    
    def subscribe(self, topic: str, callback: Callable) -> None:
        if topic not in self._message_callbacks:
            self._message_callbacks[topic] = []
        self._message_callbacks[topic].append(callback)
        
        if self._client and self._is_connected:
            self._client.subscribe(topic)
    
    def register_device(self, device: DeviceState) -> None:
        self._device_states[device.device_id] = device
        logger.info(f"已注册设备: {device.device_name} ({device.device_id})")
    
    def get_device_state(self, device_id: str) -> Optional[DeviceState]:
        return self._device_states.get(device_id)
    
    def get_all_devices(self) -> List[DeviceState]:
        return list(self._device_states.values())
    
    def disconnect(self) -> None:
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
        self._is_connected = False
        logger.info("MQTT 连接已关闭")
    
    def is_connected(self) -> bool:
        return self._is_connected


class DeviceController:
    DEVICE_TYPES = {
        "light": {
            "actions": ["turn_on", "turn_off", "set_brightness", "set_color"],
            "default_state": {"power": False, "brightness": 100, "color": "#FFFFFF"}
        },
        "air_conditioner": {
            "actions": ["turn_on", "turn_off", "set_temperature", "set_mode"],
            "default_state": {"power": False, "temperature": 24, "mode": "cool"}
        },
        "curtain": {
            "actions": ["open", "close", "set_position"],
            "default_state": {"position": 100}
        },
        "door_lock": {
            "actions": ["lock", "unlock"],
            "default_state": {"locked": True}
        },
        "camera": {
            "actions": ["start_recording", "stop_recording", "take_snapshot"],
            "default_state": {"recording": False}
        },
        "emergency_button": {
            "actions": ["trigger"],
            "default_state": {"triggered": False}
        }
    }
    
    def __init__(self, mqtt_client: Optional[MQTTClient] = None):
        self._mqtt = mqtt_client
        self._devices: Dict[str, DeviceState] = {}
        self._command_history: deque = deque(maxlen=100)
        
        logger.info("初始化设备控制器")
    
    def register_device(
        self,
        device_id: str,
        device_name: str,
        device_type: str
    ) -> DeviceState:
        if device_type not in self.DEVICE_TYPES:
            logger.warning(f"未知设备类型: {device_type}")
            device_type = "light"
        
        default_state = self.DEVICE_TYPES[device_type]["default_state"].copy()
        
        device = DeviceState(
            device_id=device_id,
            device_name=device_name,
            device_type=device_type,
            state=default_state,
            is_online=True,
            last_update=time.time()
        )
        
        self._devices[device_id] = device
        
        if self._mqtt:
            self._mqtt.register_device(device)
        
        logger.info(f"已注册设备: {device_name} ({device_id})")
        return device
    
    def send_command(
        self,
        device_id: str,
        action: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> ControlCommand:
        command = ControlCommand(
            command_id=f"cmd_{int(time.time())}",
            device_id=device_id,
            action=action,
            parameters=parameters or {},
            timestamp=time.time()
        )
        
        if device_id not in self._devices:
            command.status = "failed"
            logger.error(f"设备未找到: {device_id}")
            return command
        
        device = self._devices[device_id]
        device_type_config = self.DEVICE_TYPES.get(device.device_type, {})
        
        if action not in device_type_config.get("actions", []):
            command.status = "failed"
            logger.error(f"设备 {device_id} 不支持操作: {action}")
            return command
        
        self._execute_command(device, action, parameters or {})
        
        command.status = "success"
        self._command_history.append(command)
        
        if self._mqtt and self._mqtt.is_connected():
            topic = f"smart_home/{device_id}/command"
            self._mqtt.publish(topic, {
                "action": action,
                "parameters": parameters or {}
            })
        
        logger.info(f"执行命令: {device.device_name} - {action}")
        return command
    
    def _execute_command(
        self,
        device: DeviceState,
        action: str,
        parameters: Dict[str, Any]
    ) -> None:
        device.last_update = time.time()
        
        if action == "turn_on":
            device.state["power"] = True
        elif action == "turn_off":
            device.state["power"] = False
        elif action == "set_brightness" and "brightness" in parameters:
            device.state["brightness"] = max(0, min(100, parameters["brightness"]))
        elif action == "set_color" and "color" in parameters:
            device.state["color"] = parameters["color"]
        elif action == "set_temperature" and "temperature" in parameters:
            device.state["temperature"] = max(16, min(30, parameters["temperature"]))
        elif action == "set_mode" and "mode" in parameters:
            device.state["mode"] = parameters["mode"]
        elif action == "open":
            device.state["position"] = 100
        elif action == "close":
            device.state["position"] = 0
        elif action == "set_position" and "position" in parameters:
            device.state["position"] = max(0, min(100, parameters["position"]))
        elif action == "lock":
            device.state["locked"] = True
        elif action == "unlock":
            device.state["locked"] = False
        elif action == "start_recording":
            device.state["recording"] = True
        elif action == "stop_recording":
            device.state["recording"] = False
        elif action == "trigger":
            device.state["triggered"] = True
    
    def get_device_state(self, device_id: str) -> Optional[DeviceState]:
        return self._devices.get(device_id)
    
    def get_all_devices(self) -> List[DeviceState]:
        return list(self._devices.values())
    
    def get_devices_by_type(self, device_type: str) -> List[DeviceState]:
        return [d for d in self._devices.values() if d.device_type == device_type]
    
    def get_command_history(self) -> List[ControlCommand]:
        return list(self._command_history)


class SceneManager:
    def __init__(self, device_controller: Optional[DeviceController] = None):
        self._controller = device_controller
        self._scenes: Dict[str, SceneMode] = {}
        
        logger.info("初始化场景管理器")
    
    def create_scene(
        self,
        scene_id: str,
        scene_name: str,
        description: str,
        device_states: Dict[str, Dict[str, Any]]
    ) -> SceneMode:
        scene = SceneMode(
            scene_id=scene_id,
            scene_name=scene_name,
            description=description,
            device_states=device_states
        )
        
        self._scenes[scene_id] = scene
        logger.info(f"已创建场景: {scene_name}")
        return scene
    
    def activate_scene(self, scene_id: str) -> bool:
        if scene_id not in self._scenes:
            logger.error(f"场景未找到: {scene_id}")
            return False
        
        scene = self._scenes[scene_id]
        
        if not self._controller:
            logger.warning("设备控制器不可用")
            return False
        
        for device_id, state_changes in scene.device_states.items():
            device = self._controller.get_device_state(device_id)
            if not device:
                logger.warning(f"场景中的设备未找到: {device_id}")
                continue
            
            for action, value in state_changes.items():
                if action == "power":
                    self._controller.send_command(
                        device_id,
                        "turn_on" if value else "turn_off"
                    )
                elif action == "brightness":
                    self._controller.send_command(
                        device_id,
                        "set_brightness",
                        {"brightness": value}
                    )
                elif action == "temperature":
                    self._controller.send_command(
                        device_id,
                        "set_temperature",
                        {"temperature": value}
                    )
        
        for sid, s in self._scenes.items():
            s.is_active = (sid == scene_id)
        
        logger.info(f"已激活场景: {scene.scene_name}")
        return True
    
    def deactivate_scene(self, scene_id: str) -> bool:
        if scene_id not in self._scenes:
            return False
        
        self._scenes[scene_id].is_active = False
        logger.info(f"已停用场景: {self._scenes[scene_id].scene_name}")
        return True
    
    def get_scene(self, scene_id: str) -> Optional[SceneMode]:
        return self._scenes.get(scene_id)
    
    def get_all_scenes(self) -> List[SceneMode]:
        return list(self._scenes.values())
    
    def get_active_scenes(self) -> List[SceneMode]:
        return [s for s in self._scenes.values() if s.is_active]


class SmartHomeHub(metaclass=SingletonMeta):
    def __init__(self, smart_home_config: Optional[Dict] = None):
        self.config = smart_home_config or config.smart_home
        self._mqtt = MQTTClient(self.config)
        self._controller = DeviceController(self._mqtt)
        self._scene_manager = SceneManager(self._controller)
        
        self._is_initialized = False
        self._voice_commands: Dict[str, Callable] = {}
        self._gesture_commands: Dict[str, Callable] = {}
        
        logger.info("初始化智能家居中心")
    
    def initialize(self) -> None:
        self._mqtt.connect()
        self._register_default_devices()
        self._register_default_scenes()
        self._register_voice_commands()
        self._register_gesture_commands()
        
        self._is_initialized = True
        logger.info("智能家居中心已初始化")
    
    def _register_default_devices(self) -> None:
        default_devices = [
            ("light_living", "客厅灯", "light"),
            ("light_bedroom", "卧室灯", "light"),
            ("ac_living", "客厅空调", "air_conditioner"),
            ("curtain_living", "客厅窗帘", "curtain"),
            ("door_main", "主门锁", "door_lock"),
            ("camera_living", "客厅摄像头", "camera"),
            ("emergency_1", "紧急按钮", "emergency_button")
        ]
        
        for device_id, device_name, device_type in default_devices:
            self._controller.register_device(device_id, device_name, device_type)
    
    def _register_default_scenes(self) -> None:
        default_scenes = [
            (
                "home_mode",
                "回家模式",
                "到家时自动开启灯光和空调",
                {
                    "light_living": {"power": True, "brightness": 100},
                    "ac_living": {"power": True, "temperature": 24}
                }
            ),
            (
                "sleep_mode",
                "睡眠模式",
                "关闭灯光，拉上窗帘",
                {
                    "light_living": {"power": False},
                    "light_bedroom": {"power": False},
                    "curtain_living": {"position": 0}
                }
            ),
            (
                "emergency_mode",
                "紧急模式",
                "开启所有灯光，触发警报",
                {
                    "light_living": {"power": True, "brightness": 100},
                    "light_bedroom": {"power": True, "brightness": 100},
                    "camera_living": {"recording": True}
                }
            ),
            (
                "movie_mode",
                "观影模式",
                "调暗灯光，营造观影氛围",
                {
                    "light_living": {"power": True, "brightness": 30},
                    "curtain_living": {"position": 0}
                }
            )
        ]
        
        for scene_id, scene_name, description, device_states in default_scenes:
            self._scene_manager.create_scene(
                scene_id, scene_name, description, device_states
            )
    
    def _register_voice_commands(self) -> None:
        self._voice_commands = {
            "开灯": lambda: self._activate_scene_by_name("回家模式"),
            "关灯": lambda: self._controller.send_command("light_living", "turn_off"),
            "打开空调": lambda: self._controller.send_command("ac_living", "turn_on"),
            "关闭空调": lambda: self._controller.send_command("ac_living", "turn_off"),
            "打开窗帘": lambda: self._controller.send_command("curtain_living", "open"),
            "关闭窗帘": lambda: self._controller.send_command("curtain_living", "close"),
            "睡眠模式": lambda: self._scene_manager.activate_scene("sleep_mode"),
            "观影模式": lambda: self._scene_manager.activate_scene("movie_mode"),
            "紧急模式": lambda: self._scene_manager.activate_scene("emergency_mode"),
        }
    
    def _register_gesture_commands(self) -> None:
        self._gesture_commands = {
            "挥手": lambda: self._toggle_light("light_living"),
            "指向": lambda: self._pointing_gesture_action(),
            "双手举起": lambda: self._scene_manager.activate_scene("emergency_mode"),
        }
    
    def _activate_scene_by_name(self, scene_name: str) -> bool:
        for scene in self._scene_manager.get_all_scenes():
            if scene.scene_name == scene_name:
                return self._scene_manager.activate_scene(scene.scene_id)
        return False
    
    def _toggle_light(self, device_id: str) -> None:
        device = self._controller.get_device_state(device_id)
        if device:
            if device.state.get("power", False):
                self._controller.send_command(device_id, "turn_off")
            else:
                self._controller.send_command(device_id, "turn_on")
    
    def _pointing_gesture_action(self) -> None:
        pass
    
    def process_voice_command(self, command: str) -> Dict[str, Any]:
        if not self.config.enable_voice_control:
            return {"success": False, "message": "语音控制未启用"}
        
        command_lower = command.lower()
        
        for keyword, action in self._voice_commands.items():
            if keyword in command_lower:
                try:
                    action()
                    logger.info(f"执行语音命令: {keyword}")
                    return {"success": True, "command": keyword, "message": f"已执行: {keyword}"}
                except Exception as e:
                    logger.error(f"语音命令执行失败: {e}")
                    return {"success": False, "message": f"执行失败: {e}"}
        
        return {"success": False, "message": "未识别到有效命令"}
    
    def process_gesture(self, gesture: str) -> Dict[str, Any]:
        if not self.config.enable_gesture_control:
            return {"success": False, "message": "手势控制未启用"}
        
        if gesture in self._gesture_commands:
            try:
                self._gesture_commands[gesture]()
                logger.info(f"执行手势命令: {gesture}")
                return {"success": True, "gesture": gesture, "message": f"已执行手势: {gesture}"}
            except Exception as e:
                logger.error(f"手势命令执行失败: {e}")
                return {"success": False, "message": f"执行失败: {e}"}
        
        return {"success": False, "message": f"未处理的手势: {gesture}"}
    
    def activate_scene(self, scene_id: str) -> bool:
        return self._scene_manager.activate_scene(scene_id)
    
    def control_device(
        self,
        device_id: str,
        action: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> ControlCommand:
        return self._controller.send_command(device_id, action, parameters)
    
    def get_device_states(self) -> List[Dict[str, Any]]:
        devices = self._controller.get_all_devices()
        return [
            {
                "device_id": d.device_id,
                "device_name": d.device_name,
                "device_type": d.device_type,
                "state": d.state,
                "is_online": d.is_online,
                "last_update": d.last_update
            }
            for d in devices
        ]
    
    def get_scenes(self) -> List[Dict[str, Any]]:
        scenes = self._scene_manager.get_all_scenes()
        return [
            {
                "scene_id": s.scene_id,
                "scene_name": s.scene_name,
                "description": s.description,
                "is_active": s.is_active
            }
            for s in scenes
        ]
    
    def get_controller(self) -> DeviceController:
        return self._controller
    
    def get_scene_manager(self) -> SceneManager:
        return self._scene_manager
    
    def get_mqtt_client(self) -> MQTTClient:
        return self._mqtt
    
    def stop(self) -> None:
        self._mqtt.disconnect()
        self._is_initialized = False
        logger.info("智能家居中心已停止")
