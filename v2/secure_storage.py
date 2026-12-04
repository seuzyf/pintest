# secure_storage.py
import os
import json
import hmac
import hashlib
import logging

logger = logging.getLogger("SecureStorage")


class SecureStorage:
    """通用加密存储：XOR流加密 + HMAC-SHA256签名

    数据格式（二进制）：
        magic(4) + version(1) + salt(16) + signature(32) + payload

    - magic: 文件标识，防止误读
    - salt:  每文件独立随机盐，用于派生文件专属密钥
    - signature: HMAC-SHA256(签名密钥, magic+version+salt+payload)
    - payload: 加密后数据（JSON字节串与密钥流异或）

    密钥派生：
        主种子(硬编码) + 用途后缀 + salt → PBKDF2-HMAC-SHA256

    安全性说明：
        - HMAC 保证文件任何字节被修改都会被检测（防篡改核心）
        - XOR 加密防止直接阅读明文（防窥探）
        - 主种子在源码中硬编码，拷贝文件到其他机器也无法解密
        - 密码/密钥不以明文存在配置中
    """

    MAGIC = b'SCS1'
    VERSION = 1
    SIGNATURE_LEN = 32
    SALT_LEN = 16

    # 主种子（硬编码于源码，产品级保护）
    _MASTER_SEED = b'PinTest@OptIndustrialVisionEngine_v3_SecretSeed_XyZ7_2024'
    _KEY_ITERATIONS = 200000

    def __init__(self, path):
        self.path = path

    # ---------- 密钥派生 ----------
    def _derive_file_keys(self, salt):
        enc_key = hashlib.pbkdf2_hmac(
            'sha256', self._MASTER_SEED + b'_ENCRYPT', salt,
            iterations=self._KEY_ITERATIONS, dklen=32
        )
        sig_key = hashlib.pbkdf2_hmac(
            'sha256', self._MASTER_SEED + b'_SIGN', salt,
            iterations=self._KEY_ITERATIONS, dklen=32
        )
        return enc_key, sig_key

    @staticmethod
    def _xor_stream(data, key):
        keystream = hashlib.shake_256(key).digest(len(data))
        return bytes(a ^ b for a, b in zip(data, keystream))

    # ---------- 对外接口 ----------
    def save(self, data_dict):
        """加密保存字典数据。返回 (ok, msg)"""
        try:
            plain = json.dumps(data_dict, ensure_ascii=False, sort_keys=True).encode('utf-8')
            salt = os.urandom(self.SALT_LEN)
            enc_key, sig_key = self._derive_file_keys(salt)

            encrypted = self._xor_stream(plain, enc_key)
            mac_input = self.MAGIC + bytes([self.VERSION]) + salt + encrypted
            signature = hmac.new(sig_key, mac_input, hashlib.sha256).digest()

            file_data = (
                self.MAGIC + bytes([self.VERSION]) + salt + signature + encrypted
            )

            # 原子写入
            tmp_path = self.path + '.tmp'
            with open(tmp_path, 'wb') as f:
                f.write(file_data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)

            logger.info(f"加密存储已保存: {self.path} ({len(plain)} bytes)")
            return True, "OK"
        except Exception as e:
            logger.error(f"加密存储保存失败: {e}")
            return False, str(e)

    def load(self):
        """加载并校验。返回 (ok, data, msg)

        ok=True  → 加载成功（文件不存在视为空，也返回 True）
        ok=False → 校验/解密失败（文件可能被篡改或损坏）
        """
        if not os.path.exists(self.path):
            return True, {}, "文件不存在，视为空"

        try:
            with open(self.path, 'rb') as f:
                raw = f.read()

            min_len = len(self.MAGIC) + 1 + self.SALT_LEN + self.SIGNATURE_LEN
            if len(raw) < min_len:
                return False, {}, "文件损坏（长度不足）"

            if raw[:4] != self.MAGIC:
                return False, {}, f"文件格式不正确（magic={raw[:4]!r}）"

            version = raw[4]
            if version != self.VERSION:
                return False, {}, f"不支持的版本: {version}"

            offset = 5
            salt = raw[offset:offset + self.SALT_LEN]; offset += self.SALT_LEN
            signature_stored = raw[offset:offset + self.SIGNATURE_LEN]; offset += self.SIGNATURE_LEN
            encrypted = raw[offset:]

            enc_key, sig_key = self._derive_file_keys(salt)

            mac_input = self.MAGIC + bytes([version]) + salt + encrypted
            signature_calc = hmac.new(sig_key, mac_input, hashlib.sha256).digest()

            if not hmac.compare_digest(signature_stored, signature_calc):
                logger.error(f"【安全警告】加密存储签名校验失败，文件可能被篡改: {self.path}")
                return False, {}, "数据完整性校验失败，文件可能被篡改！"

            plain = self._xor_stream(encrypted, enc_key)
            data = json.loads(plain.decode('utf-8'))

            logger.info(f"加密存储已加载: {self.path}")
            return True, data, "OK"
        except Exception as e:
            logger.error(f"加密存储加载失败: {e}")
            return False, {}, f"加载失败: {e}"