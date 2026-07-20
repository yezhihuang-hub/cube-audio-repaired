import os
import time
from abc import ABC, abstractmethod
from typing import Any, Optional, List

from loguru import logger
from audio.conf.app_config import app_config
from audio.models.asr_models import AudioData, SentenceInfo

class ModelService(ABC):
    """
    模型服务基类，定义了模型加载、状态检查和生成接口
    支持模型懒加载和自动卸载以节省内存
    """

    def __init__(self, model_names):
        self.model: Optional[Any] = None
        self.model_path = app_config.avs_model_config.MODEL_PATH 
        self.model_names = model_names
        self._last_used_time = time.time()
        # 空闲超时时间（秒），默认 2 分钟（120秒），可通过环境变量配置
        self._idle_timeout = int(os.environ.get("MODEL_IDLE_TIMEOUT", "120"))

    def is_model_ready(self) -> bool:
        """
        检查模型是否已加载
        :return: True if loaded, False otherwise
        """
        if self._check_local_model_loaded():
            logger.info("Local model loaded, try to init")
            return self.init_model()
        if self.download_local_model():
            logger.info("Download local model success, try to init")
            return self.init_model()
        logger.error("Download local model failed")
        return False
        
    
    @abstractmethod
    def download_local_model(self) -> bool:
        """
        下载本地模型，子类需实现具体逻辑
        """
        pass
     

    @abstractmethod
    def do_init_model(self, *args, **kwargs) -> None:
        """
        加载模型，子类需实现具体逻辑
        """
        pass
    
    def init_model(self, *args, **kwargs) -> bool:
        """
        初始化模型，子类需实现具体逻辑
        """
        if self.model:
            return True 
        return self.do_init_model(*args, **kwargs)

    def _check_local_model_loaded(self) -> bool:
        """
        检查模型状态
        """
        if self.model:
            return True
        if self.model_path:
            if not os.path.exists(self.model_path):
                logger.info(f"{self.model_path} not exist")
                return False
            # 检查模型路径是否存在，不硬编码 /models 目录
            # 由于模型可能直接下载到 model_path 下，我们只需要检查目录是否存在
            return True 
        
                 
    
        
        # if not self.is_loaded():
        #     logger.error("Attempted to generate with unloaded model")
        #     raise RuntimeError("Model is not loaded")

    def generate(self, **kwargs) -> Any:
        """
        使用模型进行生成，包含状态检查
        :param kwargs: 生成参数
        :return: 生成结果
        """
        # 更新最后使用时间
        self._last_used_time = time.time()
        
        # 确保模型已加载
        self._check_local_model_loaded()
        
        # 执行生成
        audio_data = self._generate(**kwargs)
        
        # 后处理
        for data in audio_data:
            if isinstance(data, dict):
                data['sentence_info'] = self._post_process_sentences(data.get('sentence_info', []))
            else:
                data.sentence_info = self._post_process_sentences(data.sentence_info)
        return audio_data
    
    def unload_model(self):
        """
        卸载模型以释放内存
        """
        if self.model:
            logger.info("卸载模型以释放内存...")
            self.model = None
            # 子类可以在这里添加额外的清理逻辑
    
    def check_and_unload_if_idle(self):
        """
        检查是否空闲超时，如果是则卸载模型
        """
        idle_time = time.time() - self._last_used_time
        timeout = self._idle_timeout
        
        logger.debug(f"⏱️ 空闲检查 - 空闲时间: {idle_time:.1f}秒, 超时阈值: {timeout}秒")
        
        if self.model:
            logger.debug(f"✅ 模型已加载，检查空闲状态")
            if idle_time > timeout:
                logger.info(f"⏰ 模型已空闲 {idle_time:.1f}秒（超过阈值 {timeout}秒），开始卸载模型...")
                self.unload_model()
            else:
                logger.debug(f"⏳ 模型仍在活跃状态，还需等待 {timeout - idle_time:.1f}秒")
        else:
            logger.debug(f"⚠️ 模型未加载，无需卸载")

    def _post_process_sentences(self, sentence_info_list: List[Any]) -> List[Any]:
        """
        后处理：合并同说话人且不以强标点结尾的碎片句
        """
        if not sentence_info_list:
            return []
        
        merged = []
        current = None
        strong_punctuations = ("。", "？", "！", ".", "?", "!")
        
        is_dict = isinstance(sentence_info_list[0], dict)
        
        for sentence in sentence_info_list:
            if is_dict:
                sentence_text = sentence.get("text", "")
                sentence_spk = sentence.get("spk")
                sentence_end = sentence.get("end")
            else:
                sentence_text = sentence.text
                sentence_spk = sentence.spk
                sentence_end = sentence.end

            if current is None:
                if is_dict:
                    current = dict(sentence)
                else:
                    current = SentenceInfo(**sentence.model_dump())
                continue
                
            current_spk = current.get("spk") if is_dict else current.spk
            current_text = current.get("text", "") if is_dict else current.text
            
            same_spk = current_spk == sentence_spk
            no_strong_punct = not current_text.strip().endswith(strong_punctuations)
            
            if same_spk and no_strong_punct:
                if is_dict:
                    current["text"] += sentence_text
                    current["end"] = sentence_end
                else:
                    current.text += sentence_text
                    current.end = sentence_end
            else:
                merged.append(current)
                if is_dict:
                    current = dict(sentence)
                else:
                    current = SentenceInfo(**sentence.model_dump())
                
        if current is not None:
            merged.append(current)
            
        return merged

    @abstractmethod
    def _generate(self, **kwargs) -> Any:
        """
        实际生成逻辑，子类需实现
        """
        pass
