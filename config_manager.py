# config_manager.py
import json
import os
import hashlib
import secrets
import logging

logger = logging.getLogger("ConfigManager")


class ConfigManager:
    """本地配置管理：加密存储管理员密码等敏感信息"""

    DEFAULT_PASSWORD = "321321"

    def __init__(self, config_path="app_config.json"):
        self.config_path = config_path
        self.data = self._load_or_create()

    # ---------- 加密相关 ----------
    def _hash_password(self, password, salt):
        return hashlib.sha256((salt + password + salt).encode("utf-8")).hexdigest()

    def _make_default_config(self):
        salt = secrets.token_hex(16)
        pwd_hash = self._hash_password(self.DEFAULT_PASSWORD, salt)
        return {
            "version": 1,
            "salt": salt,
            "password_hash": pwd_hash,
        }

    def _save(self):
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            logger.info(f"配置文件已保存: {self.config_path}")
        except Exception as e:
            logger.error(f"保存配置文件失败: {e}")

    def _load_or_create(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "salt" in data and "password_hash" in data:
                    logger.info(f"加载配置文件: {self.config_path}")
                    return data
                logger.warning("配置文件格式不完整，将重建默认配置")
            except Exception as e:
                logger.warning(f"读取配置文件失败，将重建默认配置: {e}")

        data = self._make_default_config()
        self.data = data
        self._save()
        logger.info(f"创建默认配置文件，默认管理员密码: {self.DEFAULT_PASSWORD}")
        return data

    # ---------- 对外接口 ----------
    def verify_password(self, password):
        if not password:
            return False
        try:
            h = self._hash_password(password, self.data["salt"])
            return h == self.data["password_hash"]
        except Exception as e:
            logger.error(f"密码验证异常: {e}")
            return False

    def change_password(self, new_password):
        if not new_password or len(new_password) < 4:
            return False, "密码长度至少 4 位"
        salt = secrets.token_hex(16)
        self.data = {
            "version": 1,
            "salt": salt,
            "password_hash": self._hash_password(new_password, salt),
        }
        self._save()
        logger.info("管理员密码已更新")
        return True, "管理员密码修改成功！"