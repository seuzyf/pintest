# ng_records.py
import os
import logging
from datetime import datetime
from secure_storage import SecureStorage

logger = logging.getLogger("NGRecords")


def _get_app_dir():
    import sys
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


class NGRecordManager:
    """NG记录持久化管理器（加密存储 + 防篡改）"""

    def __init__(self, path=None):
        if path is None:
            path = os.path.join(_get_app_dir(), "ng_records.dat")
        self.storage = SecureStorage(path)
        self.records = []
        self.load_error = None      # 加载失败时的错误描述
        self.quarantined_path = None  # 损坏文件隔离路径
        self._load()

    def _load(self):
        ok, data, msg = self.storage.load()
        if not ok:
            # 数据损坏或被篡改：隔离原文件后启动空列表
            self.load_error = msg
            self.records = []
            logger.error(f"NG记录加载失败: {msg}")
            try:
                if os.path.exists(self.storage.path):
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    bad_path = f"{self.storage.path}.corrupt_{ts}.bak"
                    os.replace(self.storage.path, bad_path)
                    self.quarantined_path = bad_path
                    logger.warning(f"损坏的NG记录文件已隔离至: {bad_path}")
            except Exception as e:
                logger.error(f"隔离损坏文件失败: {e}")
            return

        self.records = data.get('records', [])
        logger.info(f"NG记录已加载: {len(self.records)} 条")

    def _save(self):
        data = {
            'records': self.records,
            'updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        ok, msg = self.storage.save(data)
        if not ok:
            logger.error(f"NG记录保存失败: {msg}")
        return ok

    # ---------- 查询 ----------
    def get_all(self):
        return list(self.records)

    def contains(self, sn):
        return any(r['sn'] == sn for r in self.records)

    def find(self, sn):
        for r in self.records:
            if r['sn'] == sn:
                return r
        return None

    # ---------- 修改 ----------
    def add(self, sn, reason="", task="", emp=""):
        sn = (sn or '').strip()
        if not sn or self.contains(sn):
            return False
        self.records.append({
            'sn': sn,
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'reason': reason,
            'task': task,
            'emp': emp,
        })
        self._save()
        logger.info(f"NG记录 新增: {sn} | 任务={task} | 员工={emp} | 原因={reason}")
        return True

    def remove(self, sn):
        sn = (sn or '').strip()
        before = len(self.records)
        self.records = [r for r in self.records if r['sn'] != sn]
        if len(self.records) < before:
            self._save()
            logger.info(f"NG记录 移除: {sn}")
            return True
        return False