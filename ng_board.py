# ng_board.py
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import logging

from ng_records import NGRecordManager

logger = logging.getLogger("NGBoard")


class PasswordDialog(tk.Toplevel):
    """与主 UI 深色主题一致的密码输入对话框"""

    def __init__(self, parent, title="管理员验证", prompt="请输入管理员密码:"):
        super().__init__(parent)
        self.title(title)
        self.configure(bg="#2E2E2E")
        self.resizable(False, False)
        self.result = None
        self.attributes("-topmost", True)
        self.transient(parent)

        self.update_idletasks()
        try:
            px, py = parent.winfo_rootx(), parent.winfo_rooty()
            pw, ph = parent.winfo_width(), parent.winfo_height()
            w, h = 340, 160
            x = px + max(0, (pw - w) // 2)
            y = py + max(0, (ph - h) // 2)
            self.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            self.geometry("340x160")

        ttk.Label(self, text=prompt, background="#2E2E2E", foreground="white",
                  font=("Segoe UI", 10)).pack(pady=(20, 8), padx=20, anchor="w")

        self.entry = ttk.Entry(self, show="*", font=("Segoe UI", 12))
        self.entry.pack(fill="x", padx=20, pady=(0, 12))
        self.entry.focus_set()

        btn_f = ttk.Frame(self)
        btn_f.pack(fill="x", padx=20, pady=(0, 15))
        ttk.Button(btn_f, text="确定", command=self._on_ok).pack(side="right", padx=(6, 0))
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
    """NG看板：显示 NG 产品 SN，支持管理员密码移除 / 复测通过自动移除

    数据由 NGRecordManager 加密持久化，UI 仅作为视图。
    """

    def __init__(self, parent, config_manager, record_manager=None):
        super().__init__(parent, bg="#3A3A3A", bd=1, relief="solid",
                         highlightthickness=1, highlightbackground="#5A5A5A")
        self.config = config_manager
        self.records = record_manager or NGRecordManager()
        self.ui_items = {}      # sn -> Frame（UI 缓存）
        self.admin_mode = False
        self.is_collapsed = False

        self._init_ui()
        self._restore_from_records()
        self._handle_load_error()

    # ---------- UI ----------
    def _init_ui(self):
        header = tk.Frame(self, bg="#B71C1C")
        header.pack(fill="x")

        self.lbl_title = tk.Label(header, text="⚠ NG看板 (0)",
                                  bg="#B71C1C", fg="white",
                                  font=("Segoe UI", 10, "bold"))
        self.lbl_title.pack(side="left", padx=8, pady=4)

        self.btn_collapse = tk.Button(header, text="▼", command=self.toggle_collapse,
                                      bg="#8B0000", fg="white", relief="flat",
                                      font=("Segoe UI", 9, "bold"), width=2, bd=0,
                                      activebackground="#6B0000", activeforeground="white")
        self.btn_collapse.pack(side="right", padx=(0, 4), pady=2)

        self.btn_admin = tk.Button(header, text="🔒", command=self.toggle_admin,
                                   bg="#8B0000", fg="white", relief="flat",
                                   font=("Segoe UI", 10), width=3, bd=0,
                                   activebackground="#6B0000", activeforeground="white")
        self.btn_admin.pack(side="right", padx=(0, 4), pady=2)
        self.btn_admin.bind("<Button-3>", self._on_admin_right_click)

        self.body = tk.Frame(self, bg="#3A3A3A")
        self.body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(self.body, bg="#3A3A3A", highlightthickness=0,
                                height=180, width=300)
        self.scrollbar = ttk.Scrollbar(self.body, orient="vertical",
                                       command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner = tk.Frame(self.canvas, bg="#3A3A3A")
        self.inner_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfig(self.inner_id, width=e.width))

        self.lbl_empty = tk.Label(self.inner, text="暂无 NG 记录 ✓",
                                  bg="#3A3A3A", fg="#888",
                                  font=("Segoe UI", 9, "italic"))
        self.lbl_empty.pack(pady=20)

        self._update_title()

    def _handle_load_error(self):
        """若持久化记录加载失败，界面提示"""
        if self.records.load_error:
            self.lbl_title.config(text="⚠ NG看板 (数据异常)", bg="#E65100")
            logger.error(f"NG看板检测到数据异常: {self.records.load_error}")

    def _restore_from_records(self):
        """启动时从持久化文件恢复已有 NG 记录"""
        for rec in self.records.get_all():
            self._add_ui_item(rec['sn'], rec.get('time', ''), rec)

    # ---------- 业务逻辑 ----------
    def _add_ui_item(self, sn, time_str, record=None):
        if sn in self.ui_items:
            return
        if not time_str:
            time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        # 缩短显示时间（完整时间在右键详情里）
        short_time = time_str[5:16] if len(time_str) >= 16 else time_str

        item = tk.Frame(self.inner, bg="#4A2A2A")
        item.pack(fill="x", pady=1, padx=2)

        lbl = tk.Label(item, text=sn, bg="#4A2A2A", fg="#FFB0B0",
                       font=("Consolas", 9, "bold"), anchor="w")
        lbl.pack(side="left", fill="x", expand=True, padx=4, pady=2)

        lbl_time = tk.Label(item, text=short_time, bg="#4A2A2A", fg="#AAA",
                            font=("Consolas", 8), width=13)
        lbl_time.pack(side="left", padx=2)

        btn_rm = tk.Button(item, text="✕", command=lambda s=sn: self.remove_item(s),
                           bg="#6B0000", fg="white", relief="flat",
                           font=("Segoe UI", 8, "bold"), width=2, bd=0,
                           activebackground="#8B0000", activeforeground="white")
        btn_rm.pack(side="right", padx=2, pady=1)

        # 右键查看详情
        def show_detail(e, s=sn):
            rec = self.records.find(s) or record or {'sn': s}
            msg = "\n".join([
                f"SN: {rec.get('sn', s)}",
                f"时间: {rec.get('time', '未知')}",
                f"任务令: {rec.get('task', '') or '未记录'}",
                f"员工号: {rec.get('emp', '') or '未记录'}",
                f"原因: {rec.get('reason', '') or '未记录'}",
            ])
            menu = tk.Menu(self, tearoff=0, bg="#2E2E2E", fg="white",
                           activebackground="#4A4A4A", activeforeground="white")
            menu.add_command(label=msg.split("\n")[0], state="disabled")
            for line in msg.split("\n")[1:]:
                menu.add_command(label=line, state="disabled")
            try:
                menu.tk_popup(e.x_root, e.y_root)
            finally:
                menu.grab_release()

        for w in (item, lbl, lbl_time):
            w.bind("<Button-3>", show_detail)

        self.ui_items[sn] = item
        self._update_title()

    def _remove_ui_item(self, sn):
        fr = self.ui_items.pop(sn, None)
        if fr:
            try:
                fr.destroy()
            except Exception:
                pass
        self._update_title()

    def _update_title(self):
        count = len(self.ui_items)
        admin_tag = " [管理员]" if self.admin_mode else ""
        self.lbl_title.config(text=f"⚠ NG看板 ({count}){admin_tag}",
                              bg="#B71C1C" if not self.records.load_error else "#E65100")

        if count == 0:
            if not self.lbl_empty.winfo_ismapped():
                self.lbl_empty.pack(pady=20)
        else:
            if self.lbl_empty.winfo_ismapped():
                self.lbl_empty.pack_forget()

    # ---------- 对外接口 ----------
    def mark_ng(self, sn, reason="", task="", emp=""):
        """标记某 SN 为 NG（加入看板 + 持久化）"""
        sn = (sn or "").strip()
        if not sn or self.records.contains(sn):
            return False
        if not self.records.add(sn, reason=reason, task=task, emp=emp):
            return False
        rec = self.records.find(sn) or {}
        self._add_ui_item(sn, rec.get('time', ''), rec)
        logger.info(f"NG看板 新增: SN={sn}")
        return True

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
            self.btn_admin.config(text="🔒", bg="#8B0000")
            self._update_title()
            logger.info("管理员模式 已退出")
            return

        pwd = PasswordDialog.ask(self.winfo_toplevel(), prompt="请输入管理员密码登录:")
        if not pwd:
            return
        if self.config.verify_password(pwd):
            self.admin_mode = True
            self.btn_admin.config(text="🔓", bg="#2E7D32")
            self._update_title()
            logger.info("管理员模式 登录成功")
        else:
            messagebox.showerror("错误", "密码错误！")

    def _on_admin_right_click(self, event):
        menu = tk.Menu(self, tearoff=0,
                       bg="#2E2E2E", fg="white",
                       activebackground="#4A4A4A", activeforeground="white")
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