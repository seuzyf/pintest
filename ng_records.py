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
    """NG记录持久化管理器（加密存储 + 防篡改 + 连续NG计数与锁定状态持久化）"""

    def __init__(self, path=None):
        if path is None:
            path = os.path.join(_get_app_dir(), "ng_records.dat")
        self.storage = SecureStorage(path)
        self.records = []
        self.lock_state = None        # 界面锁定状态持久化，防止重启绕过
        self.load_error = None        # 加载失败时的错误描述
        self.quarantined_path = None  # 损坏文件隔离路径
        self._load()

    def _load(self):
        ok, data, msg = self.storage.load()
        if not ok:
            # 数据损坏或被篡改：隔离原文件后启动空列表
            self.load_error = msg
            self.records = []
            self.lock_state = None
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

        raw_records = data.get('records', [])
        self.records = []
        for rec in raw_records:
            if not isinstance(rec, dict) or not rec.get('sn'):
                continue
            item = dict(rec)
            ng_cnt = item.get('ng_count', 1)
            item['ng_count'] = int(ng_cnt) if isinstance(ng_cnt, (int, float)) else 1
            total_cnt = item.get('total_ng_count', item['ng_count'])
            item['total_ng_count'] = int(total_cnt) if isinstance(total_cnt, (int, float)) else item['ng_count']
            self.records.append(item)

        raw_lock = data.get('lock_state', None)
        if isinstance(raw_lock, dict) and raw_lock.get('locked'):
            self.lock_state = dict(raw_lock)
        else:
            self.lock_state = None

        logger.info(
            f"NG记录已加载: {len(self.records)} 条"
            + (f"（存在未解除锁定: SN={self.lock_state.get('sn', '')}）" if self.lock_state else "")
        )

    def _save(self):
        data = {
            'records': self.records,
            'lock_state': self.lock_state,
            'updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        ok, msg = self.storage.save(data)
        if not ok:
            logger.error(f"NG记录保存失败: {msg}")
        return ok

    # ---------- 查询 ----------
    def get_all(self):
        return [dict(r) for r in self.records]

    def contains(self, sn):
        sn = (sn or '').strip()
        return any(r['sn'] == sn for r in self.records)

    def find(self, sn):
        sn = (sn or '').strip()
        for r in self.records:
            if r['sn'] == sn:
                return r
        return None

    def get_ng_count(self, sn):
        rec = self.find(sn)
        if not rec:
            return 0
        return int(rec.get('ng_count', 1))

    # ---------- 锁定状态管理 ----------
    def is_locked(self):
        return bool(self.lock_state and self.lock_state.get('locked'))

    def get_lock_state(self):
        return dict(self.lock_state) if self.is_locked() else None

    def set_locked(self, sn, ng_count, reason="", task="", emp="", lock_time=None):
        sn = (sn or '').strip()
        self.lock_state = {
            'locked': True,
            'sn': sn,
            'ng_count': int(ng_count),
            'reason': reason or f"同一 SN 连续测试 NG 达到 {ng_count} 次",
            'task': task or '',
            'emp': emp or '',
            'time': lock_time or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        self._save()
        logger.warning(
            f"界面锁定状态已持久化: SN={sn} | 连续NG={ng_count} | 任务={task} | 员工={emp}"
        )
        return dict(self.lock_state)

    def clear_lock(self, reset_sn_count=True):
        locked_sn = self.lock_state.get('sn', '') if self.lock_state else ''
        self.lock_state = None
        if reset_sn_count and locked_sn:
            rec = self.find(locked_sn)
            if rec is not None:
                rec['ng_count'] = 0
        self._save()
        logger.info(f"界面锁定状态已清除: SN={locked_sn}")
        return locked_sn

    # ---------- 修改 ----------
    def record_ng(self, sn, reason="", task="", emp=""):
        """记录一次 NG（新 SN 新增记录；已有 SN 累加 NG 次数）。

        返回 (is_new, current_ng_count)
        """
        sn = (sn or '').strip()
        if not sn:
            return False, 0

        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        existing = self.find(sn)
        if existing is not None:
            existing['ng_count'] = int(existing.get('ng_count', 1)) + 1
            existing['total_ng_count'] = int(existing.get('total_ng_count', existing['ng_count'] - 1)) + 1
            existing['time'] = now_str
            if reason:
                existing['reason'] = reason
            if task:
                existing['task'] = task
            if emp:
                existing['emp'] = emp
            self._save()
            logger.info(
                f"NG记录 累加: {sn} | 当前第 {existing['ng_count']} 次NG "
                f"(累计 {existing['total_ng_count']} 次) | 任务={task} | 员工={emp}"
            )
            return False, existing['ng_count']

        self.records.append({
            'sn': sn,
            'time': now_str,
            'reason': reason,
            'task': task,
            'emp': emp,
            'ng_count': 1,
            'total_ng_count': 1,
        })
        self._save()
        logger.info(f"NG记录 新增: {sn} | 第 1 次NG | 任务={task} | 员工={emp} | 原因={reason}")
        return True, 1

    def add(self, sn, reason="", task="", emp=""):
        """兼容旧接口：仅新增时返回 True"""
        is_new, _ = self.record_ng(sn, reason=reason, task=task, emp=emp)
        return is_new

    def remove(self, sn):
        sn = (sn or '').strip()
        before = len(self.records)
        self.records = [r for r in self.records if r['sn'] != sn]
        if len(self.records) < before:
            self._save()
            logger.info(f"NG记录 移除: {sn}")
            return True
        return False