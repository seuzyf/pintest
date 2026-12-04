# ng_board.py
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import logging

from ng_records import NGRecordManager
from ui_components import THEME

logger = logging.getLogger("NGBoard")


class PasswordDialog(tk.Toplevel):
    """与主 UI 深色工业主题一致的密码输入对话框"""

    def __init__(self, parent, title="管理员验证", prompt="请输入管理员密码:"):
        super().__init__(parent)
        self.title(title)
        self.configure(bg=THEME["bg_card"])
        self.resizable(False, False)
        self.result = None
        self.attributes("-topmost", True)
        self.transient(parent)

        self.update_idletasks()
        try:
            px, py = parent.winfo_rootx(), parent.winfo_rooty()
            pw, ph = parent.winfo_width(), parent.winfo_height()
            w, h = 380, 175
            x = px + max(0, (pw - w) // 2)
            y = py + max(0, (ph - h) // 2)
            self.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            self.geometry("380x175")

        # 顶部蓝色装饰条
        tk.Frame(self, bg=THEME["primary"], height=4).pack(fill="x")

        body = tk.Frame(self, bg=THEME["bg_card"], padx=22, pady=16)
        body.pack(fill="both", expand=True)

        tk.Label(
            body,
            text=prompt,
            bg=THEME["bg_card"],
            fg=THEME["fg_primary"],
            font=(THEME["font_family"], 10),
            anchor="w",
        ).pack(fill="x", pady=(0, 10))

        self.entry = ttk.Entry(body, show="*", font=(THEME["font_mono"], 12))
        self.entry.pack(fill="x", ipady=3, pady=(0, 16))
        self.entry.focus_set()

        btn_f = tk.Frame(body, bg=THEME["bg_card"])
        btn_f.pack(fill="x")
        ttk.Button(btn_f, text="确定", style="Primary.TButton", command=self._on_ok).pack(side="right", padx=(8, 0))
        ttk.Button(btn_f, text="取消", command=self._on_cancel).pack(side="right")

        self.entry.bind("<Return>", lambda e: self._on_ok())
        self.bind("<Escape>", lambda e: self._on_cancel())
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

        self.grab_set()

    def _on_ok(self):
        self.result = self.entry.get()
        self.destroy()

    def _on_cancel(self):
        self.result = None
        self.destroy()

    @staticmethod
    def ask(parent, prompt="请输入管理员密码:"):
        dlg = PasswordDialog(parent, prompt=prompt)
        parent.wait_window(dlg)
        return dlg.result


class NGBoard(tk.Frame):
    """NG看板：显示 NG 产品 SN 及 NG 次数，支持管理员密码移除 / 复测通过自动移除

    数据由 NGRecordManager 加密持久化，UI 仅作为视图。
    """

    def __init__(self, parent, config_manager, record_manager=None):
        super().__init__(
            parent,
            bg=THEME["bg_card"],
            bd=0,
            highlightthickness=1,
            highlightbackground=THEME["border_light"],
        )
        self.config = config_manager
        self.records = record_manager or NGRecordManager()
        self.ui_items = {}      # sn -> dict(frame, lbl_sn, lbl_cnt, lbl_time)
        self.admin_mode = False
        self.is_collapsed = False

        self._init_ui()
        self._restore_from_records()
        self._handle_load_error()

    # ---------- UI ----------
    def _init_ui(self):
        ff = THEME["font_family"]
        header = tk.Frame(self, bg=THEME["danger_dark"], padx=4, pady=3)
        header.pack(fill="x")

        self.lbl_title = tk.Label(
            header,
            text="⚠ NG看板 (0)",
            bg=THEME["danger_dark"],
            fg="#FFFFFF",
            font=(ff, 9, "bold"),
        )
        self.lbl_title.pack(side="left", padx=6, pady=3)

        self.btn_collapse = tk.Button(
            header,
            text="▼",
            command=self.toggle_collapse,
            bg="#7F1D1D",
            fg="#FFFFFF",
            relief="flat",
            font=(ff, 8, "bold"),
            width=3,
            bd=0,
            cursor="hand2",
            activebackground="#631717",
            activeforeground="#FFFFFF",
        )
        self.btn_collapse.pack(side="right", padx=(2, 2), pady=2)

        self.btn_admin = tk.Button(
            header,
            text="🔒",
            command=self.toggle_admin,
            bg="#7F1D1D",
            fg="#FFFFFF",
            relief="flat",
            font=(ff, 9),
            width=3,
            bd=0,
            cursor="hand2",
            activebackground="#631717",
            activeforeground="#FFFFFF",
        )
        self.btn_admin.pack(side="right", padx=(0, 2), pady=2)
        self.btn_admin.bind("<Button-3>", self._on_admin_right_click)

        self.body = tk.Frame(self, bg=THEME["bg_sidebar"])
        self.body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            self.body,
            bg=THEME["bg_sidebar"],
            highlightthickness=0,
            height=185,
            width=330,
        )
        self.scrollbar = ttk.Scrollbar(self.body, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner = tk.Frame(self.canvas, bg=THEME["bg_sidebar"])
        self.inner_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfig(self.inner_id, width=e.width),
        )

        self.lbl_empty = tk.Label(
            self.inner,
            text="暂无 NG 记录 ✓",
            bg=THEME["bg_sidebar"],
            fg=THEME["fg_muted"],
            font=(ff, 9),
        )
        self.lbl_empty.pack(pady=24)

        self._update_title()

    def _handle_load_error(self):
        """若持久化记录加载失败，界面提示"""
        if self.records.load_error:
            self.lbl_title.config(text="⚠ NG看板 (数据异常)", bg="#B45309")
            logger.error(f"NG看板检测到数据异常: {self.records.load_error}")

    def _restore_from_records(self):
        """启动时从持久化文件恢复已有 NG 记录"""
        for rec in self.records.get_all():
            self._add_ui_item(rec['sn'], rec.get('time', ''), rec)

    # ---------- 业务逻辑 ----------
    @staticmethod
    def _format_count_badge(ng_count, total_count):
        if ng_count <= 0 and total_count > 0:
            return f"累计{total_count}", "#475569"
        if ng_count >= 3:
            return f"×{ng_count}", "#DC2626"
        if ng_count == 2:
            return f"×{ng_count}", "#D97706"
        return f"×{ng_count}", "#64748B"

    def _add_ui_item(self, sn, time_str, record=None):
        if sn in self.ui_items:
            self._update_ui_item(sn, record)
            return
        if not time_str:
            time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        short_time = time_str[5:16] if len(time_str) >= 16 else time_str
        rec_data = record or {}
        ng_count = int(rec_data.get('ng_count', 1))
        total_count = int(rec_data.get('total_ng_count', ng_count))
        badge_txt, badge_bg = self._format_count_badge(ng_count, total_count)

        row_bg = "#2A1F24"
        item = tk.Frame(
            self.inner,
            bg=row_bg,
            highlightthickness=1,
            highlightbackground="#452930",
        )
        item.pack(fill="x", pady=2, padx=4)

        lbl = tk.Label(
            item,
            text=sn,
            bg=row_bg,
            fg="#FECACA",
            font=(THEME["font_mono"], 9, "bold"),
            anchor="w",
        )
        lbl.pack(side="left", fill="x", expand=True, padx=6, pady=4)

        lbl_cnt = tk.Label(
            item,
            text=badge_txt,
            bg=badge_bg,
            fg="#FFFFFF",
            font=(THEME["font_mono"], 8, "bold"),
            padx=5,
            pady=1,
        )
        lbl_cnt.pack(side="left", padx=3, pady=3)

        lbl_time = tk.Label(
            item,
            text=short_time,
            bg=row_bg,
            fg=THEME["fg_secondary"],
            font=(THEME["font_mono"], 8),
            width=12,
        )
        lbl_time.pack(side="left", padx=2)

        btn_rm = tk.Button(
            item,
            text="✕",
            command=lambda s=sn: self.remove_item(s),
            bg="#5B1F26",
            fg="#FCA5A5",
            relief="flat",
            font=(THEME["font_family"], 8, "bold"),
            width=2,
            bd=0,
            cursor="hand2",
            activebackground=THEME["danger"],
            activeforeground="#FFFFFF",
        )
        btn_rm.pack(side="right", padx=4, pady=3)

        # 右键查看详情
        def show_detail(e, s=sn):
            rec = self.records.find(s) or record or {'sn': s}
            msg = "\n".join([
                f"SN: {rec.get('sn', s)}",
                f"当前连续NG: {rec.get('ng_count', 1)} 次",
                f"累计NG次数: {rec.get('total_ng_count', rec.get('ng_count', 1))} 次",
                f"最近时间: {rec.get('time', '未知')}",
                f"任务令: {rec.get('task', '') or '未记录'}",
                f"员工号: {rec.get('emp', '') or '未记录'}",
                f"原因: {rec.get('reason', '') or '未记录'}",
            ])
            menu = tk.Menu(
                self,
                tearoff=0,
                bg=THEME["bg_card"],
                fg=THEME["fg_primary"],
                activebackground=THEME["bg_btn_hover"],
                activeforeground="#FFFFFF",
            )
            for line in msg.split("\n"):
                menu.add_command(label=line, state="disabled")
            try:
                menu.tk_popup(e.x_root, e.y_root)
            finally:
                menu.grab_release()

        for w in (item, lbl, lbl_cnt, lbl_time):
            w.bind("<Button-3>", show_detail)

        self.ui_items[sn] = {
            'frame': item,
            'lbl_sn': lbl,
            'lbl_cnt': lbl_cnt,
            'lbl_time': lbl_time,
        }
        self._update_title()

    def _update_ui_item(self, sn, record=None):
        entry = self.ui_items.get(sn)
        if not entry:
            return
        rec = record or self.records.find(sn) or {}
        time_str = rec.get('time', '')
        short_time = time_str[5:16] if len(time_str) >= 16 else time_str
        ng_count = int(rec.get('ng_count', 1))
        total_count = int(rec.get('total_ng_count', ng_count))
        badge_txt, badge_bg = self._format_count_badge(ng_count, total_count)
        entry['lbl_cnt'].config(text=badge_txt, bg=badge_bg)
        if short_time:
            entry['lbl_time'].config(text=short_time)

    def refresh_item(self, sn):
        """刷新指定 SN 在看板中的显示"""
        sn = (sn or "").strip()
        if sn and sn in self.ui_items:
            self._update_ui_item(sn)

    def _remove_ui_item(self, sn):
        entry = self.ui_items.pop(sn, None)
        if entry:
            try:
                entry['frame'].destroy()
            except Exception:
                pass
        self._update_title()

    def _update_title(self):
        count = len(self.ui_items)
        admin_tag = " · 管理员" if self.admin_mode else ""
        self.lbl_title.config(
            text=f"⚠ NG看板 ({count}){admin_tag}",
            bg=THEME["danger_dark"] if not self.records.load_error else "#B45309",
        )

        if count == 0:
            if not self.lbl_empty.winfo_ismapped():
                self.lbl_empty.pack(pady=24)
        else:
            if self.lbl_empty.winfo_ismapped():
                self.lbl_empty.pack_forget()

    # ---------- 对外接口 ----------
    def mark_ng(self, sn, reason="", task="", emp=""):
        """标记某 SN 为 NG（新增或累加次数 + 持久化），返回该 SN 当前连续 NG 次数"""
        sn = (sn or "").strip()
        if not sn:
            return 0
        is_new, ng_count = self.records.record_ng(sn, reason=reason, task=task, emp=emp)
        rec = self.records.find(sn) or {}
        if is_new or sn not in self.ui_items:
            self._add_ui_item(sn, rec.get('time', ''), rec)
            logger.info(f"NG看板 新增: SN={sn} (第 {ng_count} 次NG)")
        else:
            self._update_ui_item(sn, rec)
            logger.info(f"NG看板 更新: SN={sn} (第 {ng_count} 次NG)")
        return ng_count

    def mark_ok(self, sn):
        """某 SN 复测通过，自动从看板移除"""
        sn = (sn or "").strip()
        if not self.records.contains(sn):
            return False
        self.records.remove(sn)
        self._remove_ui_item(sn)
        logger.info(f"NG看板 移除(复测通过): SN={sn}")
        return True

    def remove_item(self, sn):
        """手动移除，需管理员权限"""
        if not self.admin_mode:
            pwd = PasswordDialog.ask(
                self.winfo_toplevel(),
                prompt=f"移除 SN [{sn}] 需要管理员密码:"
            )
            if not pwd:
                return False
            if not self.config.verify_password(pwd):
                logger.warning(f"移除 NG 记录验证失败: SN={sn}")
                messagebox.showerror("错误", "密码错误，无法移除！")
                return False

        self.records.remove(sn)
        self._remove_ui_item(sn)
        logger.info(f"NG看板 手动移除: SN={sn} (管理员操作)")
        return True

    # ---------- 管理员 ----------
    def toggle_admin(self):
        if self.admin_mode:
            self.admin_mode = False
            self.btn_admin.config(text="🔒", bg="#7F1D1D")
            self._update_title()
            logger.info("管理员模式 已退出")
            return

        pwd = PasswordDialog.ask(self.winfo_toplevel(), prompt="请输入管理员密码登录:")
        if not pwd:
            return
        if self.config.verify_password(pwd):
            self.admin_mode = True
            self.btn_admin.config(text="🔓", bg=THEME["success_hover"])
            self._update_title()
            logger.info("管理员模式 登录成功")
        else:
            logger.warning("管理员模式 登录验证失败")
            messagebox.showerror("错误", "密码错误！")

    def _on_admin_right_click(self, event):
        menu = tk.Menu(
            self,
            tearoff=0,
            bg=THEME["bg_card"],
            fg=THEME["fg_primary"],
            activebackground=THEME["primary"],
            activeforeground="#FFFFFF",
        )
        if self.admin_mode:
            menu.add_command(label="退出管理员登录", command=self.toggle_admin)
        else:
            menu.add_command(label="管理员登录", command=self.toggle_admin)
        menu.add_separator()
        menu.add_command(label="修改管理员密码", command=self._change_password)
        if self.records.load_error:
            menu.add_separator()
            menu.add_command(label="查看数据异常详情", command=self._show_load_error)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _show_load_error(self):
        detail = self.records.load_error or "未知"
        q_path = self.records.quarantined_path or "无"
        messagebox.showwarning(
            "NG 记录数据异常",
            f"检测到 NG 记录文件完整性校验失败，可能被篡改或损坏。\n\n"
            f"详细信息: {detail}\n"
            f"损坏文件已隔离至:\n{q_path}\n\n"
            f"看板已重置为空列表，请检查历史证据。"
        )

    def _change_password(self):
        parent = self.winfo_toplevel()
        old_pwd = PasswordDialog.ask(parent, prompt="请输入当前管理员密码:")
        if not old_pwd or not self.config.verify_password(old_pwd):
            if old_pwd:
                logger.warning("修改管理员密码验证失败：当前密码不正确")
                messagebox.showerror("错误", "当前密码错误！")
            return

        new_pwd = PasswordDialog.ask(parent, prompt="请输入新密码 (至少 4 位):")
        if not new_pwd:
            return
        if len(new_pwd) < 4:
            messagebox.showerror("错误", "密码长度至少 4 位")
            return

        confirm = PasswordDialog.ask(parent, prompt="请再次输入新密码确认:")
        if confirm != new_pwd:
            messagebox.showerror("错误", "两次输入不一致")
            return

        ok, msg = self.config.change_password(new_pwd)
        if ok:
            messagebox.showinfo("成功", msg)
        else:
            messagebox.showerror("错误", msg)

    def toggle_collapse(self):
        if self.is_collapsed:
            self.body.pack(fill="both", expand=True)
            self.btn_collapse.config(text="▼")
            self.is_collapsed = False
        else:
            self.body.pack_forget()
            self.btn_collapse.config(text="▲")
            self.is_collapsed = True

    def get_ng_count(self):
        return len(self.ui_items)

    def get_ng_list(self):
        return list(self.ui_items.keys())