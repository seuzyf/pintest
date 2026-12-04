import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2


# ======================= 统一工业深色主题 =======================
THEME = {
    "bg_root": "#14171D",
    "bg_topbar": "#181C24",
    "bg_sidebar": "#1B1F27",
    "bg_card": "#222732",
    "bg_card_alt": "#262C38",
    "bg_input": "#151922",
    "bg_canvas": "#0F1117",
    "bg_btn": "#2B3242",
    "bg_btn_hover": "#363F54",
    "bg_btn_active": "#232936",
    "border": "#2E3545",
    "border_light": "#3E475B",
    "fg_primary": "#E6EDF3",
    "fg_secondary": "#9BA6B8",
    "fg_muted": "#6E7788",
    "primary": "#2563EB",
    "primary_hover": "#3B82F6",
    "primary_active": "#1D4ED8",
    "success": "#10B981",
    "success_bg": "#11382C",
    "success_hover": "#059669",
    "warning": "#F59E0B",
    "warning_bg": "#3A2B12",
    "danger": "#EF4444",
    "danger_dark": "#991B1B",
    "danger_hover": "#DC2626",
    "danger_bg": "#381B1F",
    "font_family": "Microsoft YaHei UI",
    "font_mono": "Consolas",
}


def apply_dark_theme(root):
    """为整个 Tkinter 应用配置统一的现代工业深色 ttk 主题"""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    ff = THEME["font_family"]
    root.configure(bg=THEME["bg_root"])

    # 基础容器与文字
    style.configure(".", background=THEME["bg_sidebar"], foreground=THEME["fg_primary"], font=(ff, 9))
    style.configure("TFrame", background=THEME["bg_sidebar"])
    style.configure("Root.TFrame", background=THEME["bg_root"])
    style.configure("TopBar.TFrame", background=THEME["bg_topbar"])
    style.configure("Card.TFrame", background=THEME["bg_card"])

    style.configure("TLabel", background=THEME["bg_sidebar"], foreground=THEME["fg_primary"], font=(ff, 9))
    style.configure("Card.TLabel", background=THEME["bg_card"], foreground=THEME["fg_primary"], font=(ff, 9))
    style.configure("Muted.TLabel", background=THEME["bg_card"], foreground=THEME["fg_secondary"], font=(ff, 8))
    style.configure("Section.TLabel", background=THEME["bg_sidebar"], foreground=THEME["fg_secondary"], font=(ff, 9, "bold"))

    # LabelFrame 卡片化
    style.configure(
        "TLabelframe",
        background=THEME["bg_card"],
        bordercolor=THEME["border"],
        lightcolor=THEME["border"],
        darkcolor=THEME["border"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "TLabelframe.Label",
        background=THEME["bg_card"],
        foreground="#93C5FD",
        font=(ff, 9, "bold"),
    )

    # Notebook 选项卡
    style.configure(
        "TNotebook",
        background=THEME["bg_sidebar"],
        borderwidth=0,
        tabmargins=(2, 4, 2, 0),
    )
    style.configure(
        "TNotebook.Tab",
        background=THEME["bg_card"],
        foreground=THEME["fg_secondary"],
        padding=(12, 7),
        font=(ff, 9, "bold"),
        borderwidth=0,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", THEME["primary"]), ("active", THEME["bg_btn_hover"])],
        foreground=[("selected", "#FFFFFF"), ("active", THEME["fg_primary"])],
    )

    # 普通按钮
    style.configure(
        "TButton",
        background=THEME["bg_btn"],
        foreground=THEME["fg_primary"],
        bordercolor=THEME["border_light"],
        lightcolor=THEME["bg_btn"],
        darkcolor=THEME["bg_btn"],
        borderwidth=1,
        focusthickness=0,
        padding=(10, 6),
        font=(ff, 9),
    )
    style.map(
        "TButton",
        background=[("active", THEME["bg_btn_hover"]), ("pressed", THEME["bg_btn_active"])],
        foreground=[("disabled", THEME["fg_muted"])],
    )

    # 主操作按钮（蓝色）
    style.configure(
        "Primary.TButton",
        background=THEME["primary"],
        foreground="#FFFFFF",
        bordercolor=THEME["primary"],
        lightcolor=THEME["primary"],
        darkcolor=THEME["primary"],
        borderwidth=0,
        padding=(10, 7),
        font=(ff, 9, "bold"),
    )
    style.map(
        "Primary.TButton",
        background=[("active", THEME["primary_hover"]), ("pressed", THEME["primary_active"])],
    )

    # 成功/高亮按钮（绿色）
    style.configure(
        "Success.TButton",
        background=THEME["success"],
        foreground="#FFFFFF",
        borderwidth=0,
        padding=(10, 7),
        font=(ff, 9, "bold"),
    )
    style.map(
        "Success.TButton",
        background=[("active", THEME["success_hover"]), ("pressed", "#047857")],
    )

    # 危险/清除按钮（深红）
    style.configure(
        "Danger.TButton",
        background="#451D22",
        foreground="#FCA5A5",
        bordercolor="#7F1D1D",
        borderwidth=1,
        padding=(10, 6),
        font=(ff, 9),
    )
    style.map(
        "Danger.TButton",
        background=[("active", THEME["danger_dark"]), ("pressed", "#7F1D1D")],
        foreground=[("active", "#FFFFFF")],
    )

    # 复选框
    style.configure(
        "TCheckbutton",
        background=THEME["bg_card"],
        foreground=THEME["fg_primary"],
        indicatorcolor=THEME["bg_input"],
        indicatorbackground=THEME["bg_input"],
        font=(ff, 9),
    )
    style.map(
        "TCheckbutton",
        background=[("active", THEME["bg_card"])],
        indicatorcolor=[("selected", THEME["primary"])],
    )

    # 输入框
    style.configure(
        "TEntry",
        fieldbackground=THEME["bg_input"],
        foreground=THEME["fg_primary"],
        insertcolor=THEME["fg_primary"],
        bordercolor=THEME["border_light"],
        lightcolor=THEME["border_light"],
        darkcolor=THEME["border_light"],
        padding=(6, 4),
    )
    style.map(
        "TEntry",
        bordercolor=[("focus", THEME["primary_hover"])],
        lightcolor=[("focus", THEME["primary_hover"])],
    )

    # 分隔线
    style.configure("TSeparator", background=THEME["border"])

    # 细暗色滚动条
    style.configure(
        "Vertical.TScrollbar",
        background=THEME["bg_btn"],
        troughcolor=THEME["bg_sidebar"],
        bordercolor=THEME["bg_sidebar"],
        arrowcolor=THEME["fg_secondary"],
        gripcount=0,
        width=10,
    )
    style.map(
        "Vertical.TScrollbar",
        background=[("active", THEME["bg_btn_hover"])],
    )

    return style


def make_styled_scale(parent, **kwargs):
    """创建与深色卡片风格一致的 tk.Scale 滑块"""
    defaults = {
        "orient": "h",
        "bg": THEME["bg_card"],
        "fg": THEME["fg_primary"],
        "troughcolor": THEME["bg_input"],
        "activebackground": THEME["primary_hover"],
        "highlightthickness": 0,
        "bd": 0,
        "sliderrelief": "flat",
        "sliderlength": 18,
        "font": (THEME["font_family"], 8),
    }
    defaults.update(kwargs)
    return tk.Scale(parent, **defaults)


class ScrollableFrame(ttk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        self.canvas = tk.Canvas(self, bg=THEME["bg_sidebar"], highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.window_id = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfig(self.window_id, width=e.width))

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

    def update_scroll_bindings(self):
        def _on_mousewheel(event):
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        def bind_tree(widget):
            widget.bind("<MouseWheel>", _on_mousewheel)
            for child in widget.winfo_children():
                bind_tree(child)
        bind_tree(self.canvas)


class ZoomableCanvas(tk.Canvas):
    def __init__(self, master, **kwargs):
        kwargs.setdefault("bg", THEME["bg_canvas"])
        super().__init__(master, **kwargs, highlightthickness=0)
        self.bind("<MouseWheel>", self.on_zoom)
        self.bind("<ButtonPress-3>", self.on_pan_start)
        self.bind("<B3-Motion>", self.on_pan_drag)
        self.bind("<Configure>", self.on_resize)

        self.org_image_pil = None
        self.tk_image = None
        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._pan_start = None

    def load_image(self, cv_img):
        if cv_img is None: return
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB) if len(cv_img.shape) == 2 else cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        self.org_image_pil = Image.fromarray(cv_img)
        self._reset_view()
        self.redraw()

    def swap_image(self, cv_img):
        if cv_img is None: return
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB) if len(cv_img.shape) == 2 else cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        self.org_image_pil = Image.fromarray(cv_img)
        self.redraw()

    def _reset_view(self):
        cw, ch = self.winfo_width(), self.winfo_height()
        if not self.org_image_pil: return
        iw, ih = self.org_image_pil.size
        if cw > 0 and ch > 0:
            self.scale = min(cw/iw, ch/ih) * 0.9
            self.offset_x = (cw - iw * self.scale) / 2
            self.offset_y = (ch - ih * self.scale) / 2

    def redraw(self):
        if self.org_image_pil is None: return
        cw, ch = self.winfo_width(), self.winfo_height()
        x1 = max(0, int(-self.offset_x / self.scale))
        y1 = max(0, int(-self.offset_y / self.scale))
        iw, ih = self.org_image_pil.size
        x2 = min(iw, int((cw - self.offset_x) / self.scale) + 1)
        y2 = min(ih, int((ch - self.offset_y) / self.scale) + 1)

        if x2 <= x1 or y2 <= y1:
            self.delete("img_bg")
            return

        region = self.org_image_pil.crop((x1, y1, x2, y2))
        disp_w, disp_h = int((x2 - x1) * self.scale), int((y2 - y1) * self.scale)
        if disp_w <= 0 or disp_h <= 0: return

        self.tk_image = ImageTk.PhotoImage(region.resize((disp_w, disp_h), Image.NEAREST))
        self.delete("img_bg")
        self.create_image(x1 * self.scale + self.offset_x, y1 * self.scale + self.offset_y, image=self.tk_image, anchor="nw", tags="img_bg")
        self.tag_lower("img_bg")

    def on_zoom(self, event):
        if self.org_image_pil is None: return
        factor = 1.1 if event.delta > 0 else 0.9
        mouse_img_x = (event.x - self.offset_x) / self.scale
        mouse_img_y = (event.y - self.offset_y) / self.scale
        self.scale *= factor
        self.offset_x = event.x - mouse_img_x * self.scale
        self.offset_y = event.y - mouse_img_y * self.scale
        self.redraw()
        self.event_generate("<<ViewChanged>>")

    def on_pan_start(self, event): self._pan_start = (event.x, event.y)
    def on_pan_drag(self, event):
        if not self._pan_start: return
        self.offset_x += event.x - self._pan_start[0]
        self.offset_y += event.y - self._pan_start[1]
        self._pan_start = (event.x, event.y)
        self.redraw()
        self.event_generate("<<ViewChanged>>")

    def on_resize(self, event): self.redraw(); self.event_generate("<<ViewChanged>>")
    def img2canvas(self, ix, iy): return ix * self.scale + self.offset_x, iy * self.scale + self.offset_y
    def canvas2img(self, cx, cy): return int((cx - self.offset_x) / self.scale), int((cy - self.offset_y) / self.scale)


class SNInputDialog:
    """SN扫码输入对话框封装（深色工业风格）"""
    def __init__(self, parent, on_entered_cb):
        self.parent = parent
        self.on_entered_cb = on_entered_cb
        self.window = None
        self.x = None
        self.y = None
        self.sn_entry = None

    def close(self):
        if self.window and self.window.winfo_exists():
            try:
                self.x = self.window.winfo_x()
                self.y = self.window.winfo_y()
                self.window.destroy()
            except Exception:
                pass
        self.window = None
        self.sn_entry = None

    def show(self):
        if self.window and self.window.winfo_exists():
            self.window.focus_set()
            if self.sn_entry:
                self.sn_entry.focus_set()
            return

        self.window = tk.Toplevel(self.parent)
        self.window.title("SN 扫码输入")
        self.window.configure(bg=THEME["bg_card"])
        self.window.resizable(False, False)

        # 记忆恢复上次弹窗的位置，首次则居中于主窗口
        w, h = 440, 155
        if self.x is not None and self.y is not None:
            x_str = f"+{self.x}" if self.x >= 0 else str(self.x)
            y_str = f"+{self.y}" if self.y >= 0 else str(self.y)
            self.window.geometry(f"{w}x{h}{x_str}{y_str}")
        else:
            try:
                px, py = self.parent.winfo_rootx(), self.parent.winfo_rooty()
                pw, ph = self.parent.winfo_width(), self.parent.winfo_height()
                cx = px + max(0, (pw - w) // 2)
                cy = py + max(0, (ph - h) // 2)
                self.window.geometry(f"{w}x{h}+{cx}+{cy}")
            except Exception:
                self.window.geometry(f"{w}x{h}")

        self.window.attributes("-topmost", True)
        self.window.transient(self.parent)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        # 顶部蓝色装饰条
        tk.Frame(self.window, bg=THEME["primary"], height=4).pack(fill="x")

        body = tk.Frame(self.window, bg=THEME["bg_card"], padx=22, pady=16)
        body.pack(fill="both", expand=True)

        tk.Label(
            body,
            text="🔍 请使用扫码枪扫描产品 SN",
            bg=THEME["bg_card"],
            fg=THEME["fg_primary"],
            font=(THEME["font_family"], 11, "bold"),
            anchor="w",
        ).pack(fill="x")

        tk.Label(
            body,
            text="扫码后自动回车触发视觉检测",
            bg=THEME["bg_card"],
            fg=THEME["fg_secondary"],
            font=(THEME["font_family"], 8),
            anchor="w",
        ).pack(fill="x", pady=(2, 10))

        self.sn_entry = ttk.Entry(body, font=(THEME["font_mono"], 14))
        self.sn_entry.pack(fill="x", ipady=4)
        self.sn_entry.focus_set()

        def on_entered(event):
            sn = self.sn_entry.get().strip()
            self.close()
            self.on_entered_cb(sn)
            return "break"

        self.sn_entry.bind('<Return>', on_entered)
        self.window.bind('<Escape>', lambda e: self.close())


class ScreenLockOverlay(tk.Frame):
    """全界面锁定遮罩：同一 SN 连续测试 3 次 NG 后覆盖主窗口并拦截交互，需管理员密码解锁"""

    def __init__(self, parent, lock_info, verify_cb, on_unlocked_cb):
        super().__init__(parent, bg="#160D0F")
        self.parent = parent
        self.lock_info = lock_info or {}
        self.verify_cb = verify_cb
        self.on_unlocked_cb = on_unlocked_cb

        self._build_ui()
        self.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self.lift()
        self.grab_set()
        self.after(20, self._focus_entry)

    def _build_ui(self):
        ff = THEME["font_family"]
        outer = tk.Frame(
            self,
            bg=THEME["bg_card"],
            highlightthickness=2,
            highlightbackground=THEME["danger"],
        )
        outer.place(relx=0.5, rely=0.5, anchor="center")

        # 顶部警示色条
        tk.Frame(outer, bg=THEME["danger"], height=5).pack(fill="x")

        card = tk.Frame(outer, bg=THEME["bg_card"], padx=38, pady=28)
        card.pack(fill="both", expand=True)

        tk.Label(
            card,
            text="🔒 界面已锁定",
            bg=THEME["bg_card"],
            fg="#FF6B6B",
            font=(ff, 22, "bold"),
        ).pack(pady=(0, 8))

        sn = self.lock_info.get("sn", "未知")
        ng_count = self.lock_info.get("ng_count", 3)
        lock_time = self.lock_info.get("time", "")
        task = self.lock_info.get("task", "")
        emp = self.lock_info.get("emp", "")
        reason = self.lock_info.get("reason") or f"同一 SN 连续测试 NG 达到 {ng_count} 次"

        tk.Label(
            card,
            text=reason,
            bg=THEME["bg_card"],
            fg="#FBBF24",
            font=(ff, 11, "bold"),
        ).pack(pady=(0, 16))

        info_box = tk.Frame(
            card,
            bg="#2A1A1E",
            highlightthickness=1,
            highlightbackground="#5C282E",
            padx=18,
            pady=12,
        )
        info_box.pack(fill="x", pady=(0, 18))

        details = [
            ("触发 SN", sn),
            ("连续 NG 次数", f"{ng_count} 次"),
        ]
        if lock_time:
            details.append(("锁定时间", lock_time))
        if task or emp:
            details.append(("任务 / 工号", f"{task or '未记录'}  |  {emp or '未记录'}"))

        for label, val in details:
            row = tk.Frame(info_box, bg="#2A1A1E")
            row.pack(fill="x", pady=2)
            tk.Label(
                row,
                text=f"{label}：",
                bg="#2A1A1E",
                fg="#FCA5A5",
                font=(ff, 10),
                width=12,
                anchor="w",
            ).pack(side="left")
            tk.Label(
                row,
                text=val,
                bg="#2A1A1E",
                fg="#FFFFFF",
                font=(THEME["font_mono"], 11, "bold"),
                anchor="w",
            ).pack(side="left", fill="x", expand=True)

        tk.Label(
            card,
            text="请联系管理员核查不良品，并输入管理员密码解锁：",
            bg=THEME["bg_card"],
            fg=THEME["fg_secondary"],
            font=(ff, 9),
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        self.entry_pwd = ttk.Entry(card, show="*", font=(THEME["font_mono"], 13), width=32)
        self.entry_pwd.pack(fill="x", ipady=4, pady=(0, 8))
        self.entry_pwd.bind("<Return>", self._on_submit)

        self.lbl_error = tk.Label(
            card,
            text="",
            bg=THEME["bg_card"],
            fg="#FF6B6B",
            font=(ff, 9, "bold"),
        )
        self.lbl_error.pack(fill="x", pady=(0, 12))

        self.btn_unlock = tk.Button(
            card,
            text="🔓 验证管理员密码并解锁",
            command=self._on_submit,
            bg=THEME["danger"],
            fg="#FFFFFF",
            activebackground=THEME["danger_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            font=(ff, 11, "bold"),
            padx=20,
            pady=9,
            cursor="hand2",
        )
        self.btn_unlock.pack(fill="x")

    def _focus_entry(self):
        if self.winfo_exists():
            self.lift()
            self.entry_pwd.focus_force()

    def _on_submit(self, event=None):
        pwd = self.entry_pwd.get()
        if not pwd:
            self.lbl_error.config(text="请输入管理员密码！")
            self.entry_pwd.focus_set()
            return "break"

        if self.verify_cb(pwd):
            try:
                self.grab_release()
            except Exception:
                pass
            self.destroy()
            if self.on_unlocked_cb:
                self.on_unlocked_cb()
        else:
            self.lbl_error.config(text="管理员密码错误，请重新输入！")
            self.entry_pwd.delete(0, tk.END)
            self.entry_pwd.focus_set()
        return "break"