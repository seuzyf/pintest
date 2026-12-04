# 主 UI 文件（替换原 `import tkinter as tk.py` 的同名文件）
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
import os
import time
import json
import copy
import logging
from datetime import datetime

# 初始化全局日志系统
log_filename = f"pintest_{datetime.now().strftime('%Y%m%d')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("MainUI")

# 引入已解耦的模块
from camera_manager import OptCamera
from vision_engine import VisionEngine
from ui_components import (
    THEME, apply_dark_theme, make_styled_scale,
    ScrollableFrame, ZoomableCanvas, SNInputDialog, ScreenLockOverlay
)
from utils import save_detection_result
# ========= 新增引入 =========
from config_manager import ConfigManager
from ng_board import NGBoard
# ============================


class ModernUI(tk.Tk):
    MAX_NG_LOCK_COUNT = 3

    def __init__(self):
        super().__init__()
        self.engine = VisionEngine()
        logger.info("启动应用，引擎模块已加载")
        self.title("Pin 针偏位度视觉检测系统 · OPT AOI")
        self.geometry("1440x920")
        self.minsize(1200, 760)
        self.configure(bg=THEME["bg_root"])
        self._init_styles()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.cap = None
        self.is_live = False
        self.latest_frame = None

        self.auto_trigger_on = False
        self.last_check_time = 0
        self.preview_live = True
        self.trigger_waiting = False
        self.trigger_cooldown = False

        self.showing_result = False
        self.last_move_check_time = 0
        self.wait_remove = False

        self.cv_img = None
        self.draw_mode = None
        self.rect_start = None
        self.temp_rect_id = None

        self.tmpl_boxes = {'frame_1': [], 'pin_1': [], 'frame_2': [], 'pin_2': []}
        self.mark_boxes = []
        self.template_img = None          # 模板标准图（绘制/重建Mark时的取图来源）
        self._detect_abort_reason = None  # 本次检测中止原因（区别于NG）
        self.adjust_selected = None       # 调整模式下双击选中的框 {'type','tmpl_id'[,'pin_idx']}
        self.adjust_undo_stack = []       # 调整模式编辑撤销栈 (Ctrl+Z)

        self.test_img_list = []
        self.curr_idx = -1
        self.test_rois = []

        self.var_preview_mode = tk.BooleanVar(value=False)
        self.var_dist_thresh = tk.DoubleVar(value=50.0)
        self.var_pixel_size = tk.DoubleVar(value=5.0)

        self.var_save_path = tk.StringVar(value="")
        self.var_task_order = tk.StringVar(value="")
        self.var_emp_id = tk.StringVar(value="")
        self.current_sn = ""

        # 使用独立的扫码对话框模块
        self.sn_dialog = SNInputDialog(self, self.on_sn_entered)

        self.stats_task_order = ""
        self.stats_ok_count = 0
        self.stats_ng_count = 0
        self.stats_total_count = 0

        # ===== 调整模式状态变量 =====
        self.adjust_mode = False
        self.drag_info = None

        # ===== 锁定机制状态变量 =====
        self.is_locked = False
        self.lock_overlay = None
        self._last_sn_ng_count = 0

        # ===== 新增：配置管理器（先于 _init_layout 初始化） =====
        self.config_manager = ConfigManager()

        self._init_layout()
        self.canvas.bind("<<ViewChanged>>", self.redraw_overlays)
        self.bind('<Return>', self.capture_image)

        # 启动时恢复未解除的锁定状态（防止重启程序绕过锁定）
        saved_lock = self.ng_board.records.get_lock_state()
        if saved_lock:
            self.after(50, lambda info=saved_lock: self.lock_interface(info, persist=False))

    def _init_styles(self):
        self.style = apply_dark_theme(self)

    def _update_mode_badge(self, text, fg, bg):
        if hasattr(self, "lbl_mode_badge"):
            self.lbl_mode_badge.config(text=text, fg=fg, bg=bg)

    def _init_layout(self):
        ff = THEME["font_family"]

        # ===== 顶部工业标题状态栏 =====
        topbar = tk.Frame(self, bg=THEME["bg_topbar"], height=50)
        topbar.pack(side="top", fill="x")
        topbar.pack_propagate(False)

        title_wrap = tk.Frame(topbar, bg=THEME["bg_topbar"])
        title_wrap.pack(side="left", padx=16, pady=8)

        tk.Label(
            title_wrap,
            text="PIN 偏位度视觉检测",
            bg=THEME["bg_topbar"],
            fg=THEME["fg_primary"],
            font=(ff, 13, "bold"),
        ).pack(side="left")

        tk.Label(
            title_wrap,
            text="OPT AOI",
            bg="#1E3A8A",
            fg="#93C5FD",
            font=(THEME["font_mono"], 8, "bold"),
            padx=7,
            pady=2,
        ).pack(side="left", padx=(10, 0))

        self.lbl_mode_badge = tk.Label(
            topbar,
            text="● 相机未连接",
            bg="#262C38",
            fg=THEME["fg_secondary"],
            font=(ff, 9, "bold"),
            padx=10,
            pady=3,
        )
        self.lbl_mode_badge.pack(side="left", padx=12)

        # 右侧统计胶囊
        stats_pills = tk.Frame(topbar, bg=THEME["bg_topbar"])
        stats_pills.pack(side="right", padx=16)

        self.lbl_pill_ok = tk.Label(
            stats_pills, text="OK 0", bg=THEME["success_bg"], fg="#34D399",
            font=(THEME["font_mono"], 9, "bold"), padx=10, pady=3
        )
        self.lbl_pill_ok.pack(side="left", padx=4)

        self.lbl_pill_ng = tk.Label(
            stats_pills, text="NG 0", bg=THEME["danger_bg"], fg="#F87171",
            font=(THEME["font_mono"], 9, "bold"), padx=10, pady=3
        )
        self.lbl_pill_ng.pack(side="left", padx=4)

        self.lbl_pill_total = tk.Label(
            stats_pills, text="总计 0", bg=THEME["bg_card"], fg=THEME["fg_primary"],
            font=(THEME["font_mono"], 9, "bold"), padx=10, pady=3
        )
        self.lbl_pill_total.pack(side="left", padx=4)

        tk.Frame(self, bg=THEME["border"], height=1).pack(side="top", fill="x")

        # ===== 底部状态栏 =====
        tk.Frame(self, bg=THEME["border"], height=1).pack(side="bottom", fill="x")
        self.status_bar_frame = tk.Frame(self, bg=THEME["bg_topbar"], height=34)
        self.status_bar_frame.pack(side="bottom", fill="x")
        self.status_bar_frame.pack_propagate(False)

        self.lbl_status = tk.Label(
            self.status_bar_frame,
            text="● 就绪",
            bg=THEME["bg_topbar"],
            fg=THEME["fg_primary"],
            font=(ff, 9, "bold"),
            anchor="w",
        )
        self.lbl_status.pack(side="left", fill="x", expand=True, padx=14)

        self.lbl_stats = tk.Label(
            self.status_bar_frame,
            text="统计: 暂无数据",
            bg=THEME["bg_topbar"],
            fg="#34D399",
            font=(THEME["font_mono"], 9, "bold"),
        )
        self.lbl_stats.pack(side="right", padx=14)

        # ===== 主工作区 =====
        workspace = tk.Frame(self, bg=THEME["bg_root"])
        workspace.pack(side="top", fill="both", expand=True)

        sidebar_container = tk.Frame(
            workspace,
            bg=THEME["bg_sidebar"],
            width=345,
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        sidebar_container.pack(side="left", fill="y", padx=(8, 4), pady=8)
        sidebar_container.pack_propagate(False)

        cam_frame = ttk.LabelFrame(sidebar_container, text=" 📷 相机控制 ")
        cam_frame.pack(side="top", fill="x", padx=8, pady=(8, 6))
        cam_btn_row = tk.Frame(cam_frame, bg=THEME["bg_card"])
        cam_btn_row.pack(fill="x", padx=6, pady=6)
        self.btn_cam = ttk.Button(cam_btn_row, text="打开相机", style="Primary.TButton", command=self.toggle_camera)
        self.btn_cam.pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(cam_btn_row, text="手动取图 (Enter)", command=self.capture_image).pack(side="left", fill="x", expand=True, padx=(3, 0))

        self.sidebar = ttk.Notebook(sidebar_container)
        self.sidebar.pack(fill="both", expand=True, padx=8, pady=(2, 8))

        self.tab_template = ScrollableFrame(self.sidebar)
        self.sidebar.add(self.tab_template, text=" 1. 双模板制作 ")
        self._init_tab_template(self.tab_template.scrollable_frame)

        self.tab_detect = ScrollableFrame(self.sidebar)
        self.sidebar.add(self.tab_detect, text=" 2. 批量检测 ")
        self._init_tab_detect(self.tab_detect.scrollable_frame)

        self.sidebar.bind("<<NotebookTabChanged>>", self.on_tab_changed)

        self.after(100, lambda: self.tab_template.update_scroll_bindings())
        self.after(100, lambda: self.tab_detect.update_scroll_bindings())

        # 右侧图像视口容器
        canvas_wrap = tk.Frame(
            workspace,
            bg=THEME["bg_canvas"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        canvas_wrap.pack(side="right", fill="both", expand=True, padx=(4, 8), pady=8)

        self.canvas = ZoomableCanvas(canvas_wrap, bg=THEME["bg_canvas"])
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_down)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_up)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)
        self.bind('<Delete>', self.on_delete_key)
        self.bind('<Control-z>', self.on_undo)
        self.bind('<Escape>', self.on_escape_key)

        # ===== NG看板（浮动于视口右上角） =====
        self.ng_board = NGBoard(canvas_wrap, self.config_manager)
        self.ng_board.place(relx=1.0, rely=0.0, anchor="ne", x=-12, y=12)
        logger.info("NG看板已就绪（可通过右键管理员按钮修改管理员密码）")

    def _init_tab_template(self, p):
        f = ttk.Frame(p)
        f.pack(fill="x", padx=8, pady=8)

        ttk.Button(f, text="📂 加载标准图", style="Primary.TButton", command=self.load_img_template).pack(fill="x", pady=(0, 6))

        lf1 = ttk.LabelFrame(f, text=" 模板 1 (蓝/绿) ")
        lf1.pack(fill="x", pady=4)
        row1 = tk.Frame(lf1, bg=THEME["bg_card"])
        row1.pack(fill="x", padx=6, pady=6)
        ttk.Button(row1, text="🖊️ 基准框 [1]", command=lambda: self.set_mode('frame_1')).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(row1, text="🖊️ Pin区 [1]", command=lambda: self.set_mode('pin_1')).pack(side="left", fill="x", expand=True, padx=(3, 0))

        lf2 = ttk.LabelFrame(f, text=" 模板 2 (橙/黄) ")
        lf2.pack(fill="x", pady=4)
        row2 = tk.Frame(lf2, bg=THEME["bg_card"])
        row2.pack(fill="x", padx=6, pady=6)
        ttk.Button(row2, text="🖊️ 基准框 [2]", command=lambda: self.set_mode('frame_2')).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(row2, text="🖊️ Pin区 [2]", command=lambda: self.set_mode('pin_2')).pack(side="left", fill="x", expand=True, padx=(3, 0))

        lf3 = ttk.LabelFrame(f, text=" 定位矫正 (Mark点) ")
        lf3.pack(fill="x", pady=4)
        row3 = tk.Frame(lf3, bg=THEME["bg_card"])
        row3.pack(fill="x", padx=6, pady=6)
        ttk.Button(row3, text="🖊️ 绘制Mark", command=lambda: self.set_mode('mark')).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(row3, text="🗑️ 撤销Mark", style="Danger.TButton", command=self.delete_last_mark).pack(side="left", fill="x", expand=True, padx=(3, 0))

        ttk.Button(f, text="🗑️ 清除所有画框", style="Danger.TButton", command=self.clear_tmpl_boxes).pack(fill="x", pady=(6, 8))

        param_card = ttk.LabelFrame(f, text=" 阈值与算法参数 ")
        param_card.pack(fill="x", pady=4)
        pc = tk.Frame(param_card, bg=THEME["bg_card"])
        pc.pack(fill="x", padx=8, pady=6)

        self.s_min = make_styled_scale(pc, from_=0, to=255, label="Min Thresh", command=self.upd_view)
        self.s_min.set(80)
        self.s_min.pack(fill="x", pady=2)

        self.s_max = make_styled_scale(pc, from_=0, to=255, label="Max Thresh", command=self.upd_view)
        self.s_max.set(255)
        self.s_max.pack(fill="x", pady=2)

        self.s_area = make_styled_scale(pc, from_=1, to=100, label="Min Area")
        self.s_area.set(10)
        self.s_area.pack(fill="x", pady=2)

        self.s_edge_min_len = make_styled_scale(pc, from_=1, to=200, label="找边最小连续限制 (px)", command=self.upd_view)
        self.s_edge_min_len.set(20)
        self.s_edge_min_len.pack(fill="x", pady=2)

        param_f = tk.Frame(pc, bg=THEME["bg_card"])
        param_f.pack(fill="x", pady=(6, 4))

        dist_f = tk.Frame(param_f, bg=THEME["bg_card"])
        dist_f.pack(side="left", expand=True, fill="x", padx=(0, 4))
        ttk.Label(dist_f, text="偏移阈值(um):", style="Muted.TLabel").pack(anchor="w")
        ttk.Entry(dist_f, textvariable=self.var_dist_thresh, width=8).pack(fill="x", pady=(2, 0))

        px_f = tk.Frame(param_f, bg=THEME["bg_card"])
        px_f.pack(side="left", expand=True, fill="x", padx=(4, 0))
        ttk.Label(px_f, text="单像素(um):", style="Muted.TLabel").pack(anchor="w")
        ttk.Entry(px_f, textvariable=self.var_pixel_size, width=8).pack(fill="x", pady=(2, 0))

        ttk.Checkbutton(pc, text="开启二值化预览", variable=self.var_preview_mode, command=self.upd_view).pack(fill="x", pady=(6, 2))

        ttk.Button(f, text="⚡ 生成双模板预览", style="Primary.TButton", command=self.analyze_template).pack(fill="x", pady=(8, 4))

        self.btn_adjust = tk.Button(
            f,
            text="🔧 调整模板 (关闭)",
            command=self.toggle_adjust_mode,
            bg=THEME["bg_btn"],
            fg=THEME["fg_primary"],
            activebackground=THEME["bg_btn_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=6,
            cursor="hand2",
            font=(THEME["font_family"], 9, "bold"),
        )
        self.btn_adjust.pack(fill="x", pady=4)

        ttk.Button(f, text="💾 保存基础模板文件", command=self.save_template).pack(fill="x", pady=(4, 6))

    def _init_tab_detect(self, p):
        f = ttk.Frame(p)
        f.pack(fill="x", padx=8, pady=8)

        # 程序与文件卡片
        file_lf = ttk.LabelFrame(f, text=" 程序与样本加载 ")
        file_lf.pack(fill="x", pady=(0, 6))
        fc = tk.Frame(file_lf, bg=THEME["bg_card"])
        fc.pack(fill="x", padx=6, pady=6)

        prog_f = tk.Frame(fc, bg=THEME["bg_card"])
        prog_f.pack(fill="x", pady=(0, 4))
        ttk.Button(prog_f, text="📂 加载程序", style="Primary.TButton", command=self.load_program).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(prog_f, text="💾 保存程序", command=self.save_program).pack(side="left", fill="x", expand=True, padx=(3, 0))

        tpl_f = tk.Frame(fc, bg=THEME["bg_card"])
        tpl_f.pack(fill="x", pady=(0, 4))
        ttk.Button(tpl_f, text="📂 模板文件", command=self.load_template_file).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(tpl_f, text="📂 测试文件夹", command=self.load_test_folder).pack(side="left", fill="x", expand=True, padx=(3, 0))

        nav = tk.Frame(fc, bg=THEME["bg_card"])
        nav.pack(fill="x", pady=(2, 0))
        ttk.Button(nav, text="◀ 上张", width=7, command=self.prev_img).pack(side="left")
        self.lbl_idx = tk.Label(nav, text="0 / 0", bg=THEME["bg_card"], fg=THEME["fg_secondary"], font=(THEME["font_mono"], 9, "bold"))
        self.lbl_idx.pack(side="left", expand=True)
        ttk.Button(nav, text="下张 ▶", width=7, command=self.next_img).pack(side="right")

        # 数据存储卡片
        path_lf = ttk.LabelFrame(f, text=" 任务与归档设置 ")
        path_lf.pack(fill="x", pady=5)
        pc = tk.Frame(path_lf, bg=THEME["bg_card"])
        pc.pack(fill="x", padx=6, pady=6)

        task_emp_frame = tk.Frame(pc, bg=THEME["bg_card"])
        task_emp_frame.pack(fill="x", pady=(0, 6))

        t_box = tk.Frame(task_emp_frame, bg=THEME["bg_card"])
        t_box.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Label(t_box, text="任务令:", style="Muted.TLabel").pack(anchor="w")
        self.entry_task = tk.Entry(
            t_box, textvariable=self.var_task_order,
            bg=THEME["bg_input"], fg=THEME["fg_primary"], insertbackground=THEME["fg_primary"],
            relief="flat", highlightthickness=1, highlightbackground=THEME["border_light"],
            highlightcolor=THEME["primary_hover"], font=(THEME["font_mono"], 10)
        )
        self.entry_task.pack(fill="x", ipady=3, pady=(2, 0))

        e_box = tk.Frame(task_emp_frame, bg=THEME["bg_card"])
        e_box.pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Label(e_box, text="测试员工号:", style="Muted.TLabel").pack(anchor="w")
        self.entry_emp = tk.Entry(
            e_box, textvariable=self.var_emp_id,
            bg=THEME["bg_input"], fg=THEME["fg_primary"], insertbackground=THEME["fg_primary"],
            relief="flat", highlightthickness=1, highlightbackground=THEME["border_light"],
            highlightcolor=THEME["primary_hover"], font=(THEME["font_mono"], 10)
        )
        self.entry_emp.pack(fill="x", ipady=3, pady=(2, 0))

        ttk.Button(pc, text="📁 设置根保存路径", command=self.select_save_path).pack(fill="x", pady=(0, 4))

        self.lbl_save_path = tk.Label(
            pc,
            text="【未设置保存路径】",
            bg=THEME["bg_card"],
            fg="#F87171",
            font=(THEME["font_family"], 8),
            anchor="w",
            wraplength=280,
            justify="left",
        )
        if self.var_save_path.get():
            self.lbl_save_path.config(text=self.var_save_path.get(), fg=THEME["fg_secondary"])
        self.lbl_save_path.pack(fill="x")

        # 扫码触发卡片
        sn_lf = ttk.LabelFrame(f, text=" 扫码触发检测 (SN输入) ")
        sn_lf.pack(fill="x", pady=5)
        sc = tk.Frame(sn_lf, bg=THEME["bg_card"])
        sc.pack(fill="x", padx=6, pady=6)
        ttk.Button(sc, text="🔍 扫码枪输入 SN (弹窗)", style="Primary.TButton", command=self.open_sn_dialog).pack(fill="x")
        tk.Label(
            sc,
            text=f"安全规则：同一 SN 连续 {self.MAX_NG_LOCK_COUNT} 次 NG 自动锁定界面",
            bg=THEME["bg_card"],
            fg=THEME["fg_muted"],
            font=(THEME["font_family"], 8),
            anchor="w",
        ).pack(fill="x", pady=(5, 0))

        # 自动触发卡片
        auto_lf = ttk.LabelFrame(f, text=" 自动触发检测 (需Mark点) ")
        auto_lf.pack(fill="x", pady=5)
        ac = tk.Frame(auto_lf, bg=THEME["bg_card"])
        ac.pack(fill="x", padx=6, pady=6)

        self.var_auto_trigger = tk.BooleanVar(value=False)
        self.chk_auto = ttk.Checkbutton(ac, text="勾选开启自动检测", variable=self.var_auto_trigger, command=self.on_auto_switch)
        self.chk_auto.pack(anchor="w", pady=(0, 4))

        self.var_delay = tk.DoubleVar(value=0.5)
        make_styled_scale(ac, from_=0, to=10, resolution=0.1, label="匹配后延迟触发 (0-10s)", variable=self.var_delay).pack(fill="x", pady=2)

        self.var_mark_exp = tk.IntVar(value=20)
        make_styled_scale(ac, from_=0, to=100, label="Mark点搜索外扩 (0-100%, 失败自动全图搜索)", variable=self.var_mark_exp).pack(fill="x", pady=2)

        # 检测画框卡片
        roi_lf = ttk.LabelFrame(f, text=" 检测区域 (ROI) ")
        roi_lf.pack(fill="x", pady=5)
        rc = tk.Frame(roi_lf, bg=THEME["bg_card"])
        rc.pack(fill="x", padx=6, pady=6)

        r1 = tk.Frame(rc, bg=THEME["bg_card"])
        r1.pack(fill="x", pady=(0, 4))
        ttk.Button(r1, text="📥 模板1框", command=lambda: self.load_tmpl_roi('1')).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(r1, text="📥 模板2框", command=lambda: self.load_tmpl_roi('2')).pack(side="left", fill="x", expand=True, padx=(3, 0))

        r2 = tk.Frame(rc, bg=THEME["bg_card"])
        r2.pack(fill="x", pady=(0, 4))
        ttk.Button(r2, text="🖊️ 待测区(T1)", command=lambda: self.set_mode('test_roi_1')).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(r2, text="🖊️ 待测区(T2)", command=lambda: self.set_mode('test_roi_2')).pack(side="left", fill="x", expand=True, padx=(3, 0))

        ttk.Button(rc, text="🗑️ 清除当前检测框", style="Danger.TButton", command=self.clear_test_boxes).pack(fill="x")

        ttk.Button(f, text="▶ 开始手动检测", style="Success.TButton", command=self.run_detection).pack(fill="x", pady=(10, 6))

    # ================= 调整模式相关 =================
    def toggle_adjust_mode(self):
        if not self.engine.preview_results:
            messagebox.showwarning("警告", "请先生成模板预览！")
            return
        if self.adjust_mode:
            self.exit_adjust_mode()
        else:
            self.adjust_mode = True
            self.draw_mode = None
            self.temp_rect_id = None
            self.btn_adjust.config(text="🔧 调整模板 (已开启)", bg=THEME["success"], fg="#FFFFFF")
            self.lbl_status.config(text="调整模式已开启：双击选中框（变色）后按住拖动；Del删除Pin框，Ctrl+Z撤销，Esc取消选中。单击不会移动，防止误触。")
            logger.info("调整模式开启")

    def exit_adjust_mode(self):
        if self.adjust_mode:
            self.adjust_mode = False
            self.btn_adjust.config(text="🔧 调整模板 (关闭)", bg=THEME["bg_btn"], fg=THEME["fg_primary"])
            self.lbl_status.config(text="调整模式已关闭。")
            self.drag_info = None
            self.adjust_selected = None
            logger.info("调整模式关闭")

    # ================= 相机控制 =================
    def toggle_camera(self):
        if not self.is_live:
            try:
                logger.info("尝试打开相机...")
                self.cap = OptCamera()
            except Exception as e:
                logger.error(f"相机连接异常: {e}")
                messagebox.showerror("相机连接失败", str(e))
                return

            if not self.cap.isOpened():
                logger.error("相机连接失败")
                messagebox.showerror("相机错误", "无法连接到 OPT 相机！\n请检查设备连接或 SDK 驱动是否正常。")
                return

            self.is_live = True
            self.preview_live = True
            self.btn_cam.config(text="关闭相机/恢复实时")
            self._update_mode_badge("● 实时预览中", "#34D399", THEME["success_bg"])
            self.update_camera()
        else:
            if not self.preview_live:
                logger.info("人工操作: 恢复相机实时预览")
                self.preview_live = True
                self.showing_result = False
                self.engine.detect_results = []
                self.redraw_overlays()
                self.lbl_status.config(text="已手动恢复实时预览。等待产品...")
                self.wait_remove = True
            else:
                logger.info("关闭相机")
                self.is_live = False
                if self.cap: self.cap.release()
                self.btn_cam.config(text="打开相机")
                self._update_mode_badge("● 相机未连接", THEME["fg_secondary"], "#262C38")
                self.lbl_status.config(text="相机已关闭")

    def update_camera(self):
        if self.is_live and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.latest_frame = frame

                if getattr(self, 'wait_remove', False) and self.engine.marks:
                    now = time.time()
                    if now - getattr(self, 'last_move_check_time', 0) >= 0.5:
                        self.last_move_check_time = now
                        matched, _ = self.engine.match_marks(frame, self.var_mark_exp.get())
                        if not matched:
                            logger.info("工件已移出视野，清除结果并重置触发状态")
                            self.wait_remove = False

                            if self.preview_live:
                                self.showing_result = False
                                self.engine.detect_results = []
                                self.redraw_overlays()

                            self.lbl_status.config(text="工件已移走，等待下一个产品...")

                            if self.auto_trigger_on:
                                self.trigger_cooldown = False

                elif not self.is_locked and self.auto_trigger_on and self.engine.marks and not getattr(self, 'showing_result', False) and not getattr(self, 'wait_remove', False):
                    now = time.time()
                    if now - self.last_check_time >= 1.0:
                        self.last_check_time = now
                        if not self.trigger_waiting and not self.trigger_cooldown:
                            matched, _ = self.engine.match_marks(frame, self.var_mark_exp.get())
                            if matched:
                                logger.info(f"Mark点匹配成功，准备延迟触发")
                                self.trigger_waiting = True
                                delay_ms = int(self.var_delay.get() * 1000)
                                self.lbl_status.config(text=f"匹配到Mark，延迟 {delay_ms/1000.0}秒后检测...")
                                self.after(delay_ms, self.do_auto_trigger)

                if self.preview_live:
                    self.cv_img = frame.copy()
                    self.canvas.swap_image(self.cv_img)

        self.after(30, self.update_camera)

    def do_auto_trigger(self):
        if self.is_locked or not self.auto_trigger_on:
            self.trigger_waiting = False
            return

        self.capture_image(skip_detect=True)
        if self.cv_img is not None:
            logger.info("执行自动触发检测...")
            self.run_detection()

        self.trigger_waiting = False
        # 检测中止（如Mark匹配失败）时不进入冷却，允许下一周期重试；正常OK/NG则冷却
        self.trigger_cooldown = not bool(getattr(self, '_detect_abort_reason', None))

    def capture_image(self, event=None, skip_detect=False):
        if self.is_locked:
            return
        if self.latest_frame is None:
            messagebox.showwarning("提示", "当前没有图像，请先加载图片或打开相机")
            return

        self.cv_img = self.latest_frame.copy()

        if self.sidebar.index("current") == 0:
            if self.is_live: self.preview_live = False
            self.lbl_status.config(text="已手动取图，预览画面已锁定（点击相机按钮恢复）。")

        self.canvas.load_image(self.cv_img)
        self.redraw_overlays()

        if self.sidebar.index("current") == 1 and not self.auto_trigger_on and not skip_detect:
            self.run_detection()

    # ================= 程序/模板存取 =================
    def save_program(self):
        f = filedialog.asksaveasfilename(defaultextension=".json", title="保存程序", filetypes=[("JSON Files", "*.json")])
        if not f: return
        try:
            if self.mark_boxes and self.template_img is not None:
                self.engine.set_marks(self.template_img, self.mark_boxes)  # 确保程序文件包含最新Mark
            prog_data = {
                "templates": self.engine.templates,
                "test_rois": self.test_rois,
                "params": {
                    "s_min": self.s_min.get(),
                    "s_max": self.s_max.get(),
                    "s_area": self.s_area.get(),
                    "edge_min_len": self.s_edge_min_len.get(),
                    "dist_thresh": self.var_dist_thresh.get(),
                    "pixel_size": self.var_pixel_size.get(),
                    "save_path": self.var_save_path.get(),
                    "delay": self.var_delay.get(),
                    "mark_exp": self.var_mark_exp.get()
                }
            }
            with open(f, 'w', encoding='utf-8') as file:
                json.dump(prog_data, file, ensure_ascii=False, indent=2)
            messagebox.showinfo("成功", "程序保存成功！")
            logger.info(f"程序保存至: {f}")
        except Exception as e:
            logger.error(f"保存程序失败: {e}")
            messagebox.showerror("错误", f"保存程序失败: {e}")

    def load_program(self):
        f = filedialog.askopenfilename(title="加载程序", filetypes=[("JSON Files", "*.json")])
        if not f: return
        try:
            with open(f, 'r', encoding='utf-8') as file:
                prog_data = json.load(file)

            if "templates" in prog_data and "params" in prog_data:
                p = prog_data["params"]
                self.s_min.set(p.get("s_min", 80))
                self.s_max.set(p.get("s_max", 255))
                self.s_area.set(p.get("s_area", 10))
                self.s_edge_min_len.set(p.get("edge_min_len", 20))
                self.var_dist_thresh.set(p.get("dist_thresh", 50.0))
                self.var_pixel_size.set(p.get("pixel_size", 5.0))
                self.var_delay.set(p.get("delay", 0.5))
                self.var_mark_exp.set(p.get("mark_exp", 20))

                save_path = p.get("save_path", "")
                self.var_save_path.set(save_path)
                if save_path:
                    self.lbl_save_path.config(fg=THEME["fg_secondary"], text=save_path)
                else:
                    self.lbl_save_path.config(fg="#F87171", text="【未设置保存路径】")

                self.test_rois = prog_data.get("test_rois", [])

                self.engine.templates = prog_data["templates"]
                self.engine.marks = []
                if 'marks' in self.engine.templates:
                    for m in self.engine.templates['marks']:
                        img_cv = self.engine._decode_img(m['img_b64'])
                        self.engine.marks.append({
                            'box': m['box'],
                            'img_cv2': img_cv,
                            'img_b64': m['img_b64']
                        })

                self.mark_boxes = [m['box'] for m in self.engine.marks]
                self.template_img = None  # 旧标准图作废：重新加载标准图后再从mark_boxes同步Mark
                self.redraw_overlays()
                messagebox.showinfo("成功", "程序加载成功，请直接输入任务令与工号进行检测！")
                self.lbl_status.config(text="程序全部参数与模板已复原")
            else:
                messagebox.showwarning("格式不符", "该文件并非完整程序配置，将尝试仅作模板文件加载...")
                self.load_template_file(f)
        except Exception as e:
            logger.error(f"加载程序失败: {e}")
            messagebox.showerror("错误", f"加载程序失败: {e}")

    def select_save_path(self):
        path = filedialog.askdirectory(title="选择检测图片保存根路径")
        if path:
            self.var_save_path.set(path)
            self.lbl_save_path.config(fg=THEME["fg_secondary"], text=path)
            logger.info(f"图片自动保存根路径已设置为: {path}")

    # ================= 界面锁定与管理员解锁 =================
    def lock_interface(self, lock_info, persist=True):
        """锁定整个主界面，直至管理员输入正确密码解锁"""
        if self.is_locked and self.lock_overlay and self.lock_overlay.winfo_exists():
            self.lock_overlay.lift()
            return

        sn = (lock_info.get("sn") or "").strip()
        ng_count = int(lock_info.get("ng_count", self.MAX_NG_LOCK_COUNT))
        task = lock_info.get("task", "")
        emp = lock_info.get("emp", "")
        reason = lock_info.get("reason") or f"同一 SN 连续测试 NG 达到 {ng_count} 次"
        lock_time = lock_info.get("time") or datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        self.is_locked = True
        self.current_sn = ""
        self.sn_dialog.close()

        # 锁定期间暂停自动触发检测
        if self.auto_trigger_on:
            self.auto_trigger_on = False
            self.var_auto_trigger.set(False)
        self.trigger_waiting = False

        if persist:
            lock_info = self.ng_board.records.set_locked(
                sn=sn,
                ng_count=ng_count,
                reason=reason,
                task=task,
                emp=emp,
                lock_time=lock_time,
            )
        else:
            lock_info = {
                "locked": True,
                "sn": sn,
                "ng_count": ng_count,
                "reason": reason,
                "task": task,
                "emp": emp,
                "time": lock_time,
            }

        self.lbl_status.config(
            text=f"【界面已锁定】SN [{sn}] 连续 {ng_count} 次检测 NG，请输入管理员密码解锁！"
        )
        self._update_mode_badge("🔒 界面已锁定", "#FCA5A5", THEME["danger_bg"])
        logger.warning(f"界面已锁定: SN={sn} | 连续NG次数={ng_count}")

        self.lock_overlay = ScreenLockOverlay(
            self,
            lock_info=lock_info,
            verify_cb=self._verify_unlock_password,
            on_unlocked_cb=self._on_interface_unlocked,
        )

    def _verify_unlock_password(self, password):
        ok = self.config_manager.verify_password(password)
        if not ok:
            logger.warning("界面解锁失败：管理员密码验证未通过")
        return ok

    def _on_interface_unlocked(self):
        unlocked_sn = self.ng_board.records.clear_lock(reset_sn_count=True)
        if unlocked_sn:
            self.ng_board.refresh_item(unlocked_sn)
        self.is_locked = False
        self.lock_overlay = None
        self.lbl_status.config(text="管理员已解锁界面，请确认产品状态后继续操作。")
        if self.is_live:
            self._update_mode_badge("● 实时预览中", "#34D399", THEME["success_bg"])
        else:
            self._update_mode_badge("● 相机未连接", THEME["fg_secondary"], "#262C38")
        logger.info(f"管理员验证通过，界面已解锁: SN={unlocked_sn}")

    # ================= 扫码触发 =================
    def open_sn_dialog(self):
        if self.is_locked:
            return
        if not self.test_rois:
            messagebox.showwarning("警告", "请先绘制或加载待测区，再开启扫码检测！")
            return
        self.sn_dialog.show()

    def on_sn_entered(self, sn):
        if self.is_locked:
            return
        self.current_sn = sn
        self.after(100, self.trigger_sn_detection)

    def trigger_sn_detection(self):
        if self.is_locked:
            self.current_sn = ""
            return
        self.capture_image(skip_detect=True)
        if self.cv_img is None:
            messagebox.showerror("错误", "未能获取图像，请检查相机状态")
            self.current_sn = ""
            return

        self._last_sn_ng_count = 0
        is_ok = self.run_detection()

        if self.is_locked:
            self.current_sn = ""
            return

        abort_reason = getattr(self, '_detect_abort_reason', None)
        if not is_ok and abort_reason:
            self.lbl_status.config(text=f"[{self.current_sn}] 检测中止：{abort_reason}")
            messagebox.showwarning("检测中止", f"SN: {self.current_sn}\n\n{abort_reason}\n\n（本次不计入NG次数）")
            self.current_sn = ""
            self.after(500, self.open_sn_dialog)
            return

        if is_ok:
            self.lbl_status.config(text=f"[{self.current_sn}] 检测OK。定格展示中，3秒后恢复。")
            self.current_sn = ""
            self.after(500, self.open_sn_dialog)
        else:
            ng_cnt = self._last_sn_ng_count
            self.lbl_status.config(
                text=f"[{self.current_sn}] 检测NG（第 {ng_cnt}/{self.MAX_NG_LOCK_COUNT} 次）！需要人工确认！"
            )
            messagebox.showwarning(
                "检测 NG",
                f"SN: {self.current_sn}\n\n"
                f"该产品检测出不良 (NG) 或出现错误（当前连续 NG：{ng_cnt}/{self.MAX_NG_LOCK_COUNT} 次，"
                f"满 {self.MAX_NG_LOCK_COUNT} 次将锁定界面），请手动确认！"
            )
            self.current_sn = ""
            if not self.is_locked:
                self.after(500, self.open_sn_dialog)

    def update_task_stats(self, is_ok):
        current_task = self.var_task_order.get().strip()
        if not current_task:
            current_task = "未命名任务"

        if current_task != self.stats_task_order:
            self.stats_task_order = current_task
            self.stats_ok_count = 0
            self.stats_ng_count = 0
            self.stats_total_count = 0

        self.stats_total_count += 1
        if is_ok:
            self.stats_ok_count += 1
        else:
            self.stats_ng_count += 1

        emp_id = self.var_emp_id.get().strip()
        emp_info = f", 测试员工号: {emp_id}" if emp_id else ""

        stats_text = f"任务: {self.stats_task_order} | OK: {self.stats_ok_count} | NG: {self.stats_ng_count} | 总计: {self.stats_total_count}"

        self.lbl_stats.config(text=stats_text)
        if hasattr(self, "lbl_pill_ok"):
            self.lbl_pill_ok.config(text=f"OK {self.stats_ok_count}")
            self.lbl_pill_ng.config(text=f"NG {self.stats_ng_count}")
            self.lbl_pill_total.config(text=f"总计 {self.stats_total_count}")
        logger.info(f"【测试统计】{stats_text}{emp_info}")

    def on_auto_switch(self):
        if self.is_locked:
            self.var_auto_trigger.set(False)
            self.auto_trigger_on = False
            return
        state = self.var_auto_trigger.get()
        if state and not self.engine.marks:
            messagebox.showwarning("警告", "当前模板未包含Mark点！请先在模板制作页面绘制并保存包含Mark点的模板。")
            self.var_auto_trigger.set(False)
            self.auto_trigger_on = False
            return
        self.auto_trigger_on = state
        logger.info(f"自动触发状态切换为: {state}")
        self.lbl_status.config(text=f"自动触发已{'开启' if state else '关闭'}")

    def on_tab_changed(self, e):
        self.exit_adjust_mode()
        self.draw_mode = None
        self.showing_result = False
        self.engine.detect_results = []
        self.lbl_status.config(text="模式切换")
        self.redraw_overlays()

    def set_mode(self, mode):
        if self.adjust_mode:
            self.exit_adjust_mode()
        self.draw_mode = mode
        self.lbl_status.config(text=f"当前绘制: {mode}")

    def _sync_marks_from_ui(self):
        """Mark框变化后，用模板标准图立即重建引擎内Mark（保证检测与保存程序时Mark已生效）"""
        src = self.template_img if self.template_img is not None else self.cv_img
        if src is None:
            return
        self.engine.set_marks(src, self.mark_boxes)

    def delete_last_mark(self):
        if self.mark_boxes:
            self.mark_boxes.pop()
            self._sync_marks_from_ui()
            self.redraw_overlays()

    def upd_view(self, v=None):
        if self.sidebar.index("current") == 0 and self.var_preview_mode.get():
            if self.cv_img is None: return
            gray = cv2.cvtColor(self.cv_img, cv2.COLOR_BGR2GRAY)
            _, b = cv2.threshold(gray, int(self.s_min.get()), 255, cv2.THRESH_BINARY)
            self.canvas.swap_image(b)
        elif self.cv_img is not None:
            self.canvas.swap_image(self.cv_img)

    def load_img_template(self):
        p = filedialog.askopenfilename()
        if p:
            logger.info(f"加载标准图: {p}")
            self.cv_img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.latest_frame = self.cv_img.copy()
            self.template_img = self.cv_img.copy()
            self.canvas.load_image(self.cv_img)
            self.clear_tmpl_boxes()

    def clear_tmpl_boxes(self):
        self.exit_adjust_mode()
        self.tmpl_boxes = {'frame_1': [], 'pin_1': [], 'frame_2': [], 'pin_2': []}
        self.mark_boxes = []
        self.engine.preview_results = []
        self.redraw_overlays()

    def analyze_template(self):
        if self.cv_img is None: return
        self.template_img = self.cv_img.copy()
        self.var_preview_mode.set(False); self.upd_view()
        params = {
            "thresh_min": self.s_min.get(),
            "thresh_max": self.s_max.get(),
            "area_min": self.s_area.get(),
            "edge_min_len": self.s_edge_min_len.get()
        }
        try:
            msg = self.engine.process_all_templates(self.cv_img, self.tmpl_boxes, params)
            self.engine.set_marks(self.template_img, self.mark_boxes)
            if self.adjust_mode:
                self.exit_adjust_mode()
            self.redraw_overlays()
            self.lbl_status.config(text=f"生成成功: {msg}")
        except Exception as e:
            logger.error(f"生成双模板预览报错: {e}")
            messagebox.showerror("Error", str(e))

    def save_template(self):
        f = filedialog.asksaveasfilename(defaultextension=".json")
        if f:
            try:
                # 优先用模板标准图裁Mark(检测矫正可能已改写cv_img)
                src = self.template_img if self.template_img is not None else self.cv_img
                self.engine.save_template(f, src, self.mark_boxes)
                messagebox.showinfo("OK", "保存成功")
            except Exception as e:
                messagebox.showerror("Err", str(e))

    def load_template_file(self, filepath=None):
        f = filepath or filedialog.askopenfilename(filetypes=[("JSON Files", "*.json")])
        if f:
            ok, msg = self.engine.load_template_file(f)
            self.mark_boxes = [m['box'] for m in self.engine.marks]
            self.lbl_status.config(text=msg)
            self.redraw_overlays()

    def load_tmpl_roi(self, tid):
        data = self.engine.templates.get(tid)
        if data:
            if 'user_frame_boxes' in data and data['user_frame_boxes']:
                for box in data['user_frame_boxes']:
                    x, y, w, h = box
                    self.test_rois.append((x, y, w, h, tid))
                self.redraw_overlays()
                self.lbl_status.config(text=f"已成功加载模板 {tid} 的用户原始手绘检测框。")
            elif 'metal_box' in data:
                x, y, w, h = data['metal_box']
                self.test_rois.append((x, y, w, h, tid))
                self.redraw_overlays()
                self.lbl_status.config(text=f"已成功加载模板 {tid} 的基准检测框 (旧版数据兼容)。")
            else:
                messagebox.showwarning("警告", f"模板{tid}无检测框数据，请先生成并保存。")
        else:
            messagebox.showwarning("警告", f"未找到模板{tid}。")

    def load_test_folder(self):
        d = filedialog.askdirectory()
        if d:
            logger.info(f"加载测试文件夹: {d}")
            self.test_img_list = [os.path.join(d,x) for x in os.listdir(d) if x.endswith(('.jpg','.png','.bmp'))]
            if self.test_img_list:
                self.curr_idx = 0; self._load_test_img()

    def prev_img(self):
        if self.curr_idx > 0: self.curr_idx -= 1; self._load_test_img()

    def next_img(self):
        if self.curr_idx < len(self.test_img_list)-1: self.curr_idx += 1; self._load_test_img()

    def _load_test_img(self):
        p = self.test_img_list[self.curr_idx]
        logger.info(f"加载测试图像: {p}")
        self.cv_img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.latest_frame = self.cv_img.copy()
        self.canvas.load_image(self.cv_img)
        self.test_rois = []
        self.engine.detect_results = []
        self.redraw_overlays()
        self.lbl_idx.config(text=f"{self.curr_idx+1}/{len(self.test_img_list)}")

    def clear_test_boxes(self):
        self.test_rois = []
        self.engine.detect_results = []
        self.showing_result = False
        self.redraw_overlays()

    # ================= 检测主流程 =================
    def run_detection(self):
        if self.is_locked:
            return False
        self._detect_abort_reason = None
        task = self.var_task_order.get().strip()
        emp = self.var_emp_id.get().strip()
        path = self.var_save_path.get().strip()

        valid = True
        if not task:
            self.entry_task.config(bg="#4C1D24")
            valid = False
        else:
            self.entry_task.config(bg=THEME["bg_input"])

        if not emp:
            self.entry_emp.config(bg="#4C1D24")
            valid = False
        else:
            self.entry_emp.config(bg=THEME["bg_input"])

        if not path:
            self.lbl_save_path.config(fg="#F87171", text="【未设置保存路径 - 点击上方按钮设置】")
            valid = False
        else:
            self.lbl_save_path.config(fg=THEME["fg_secondary"], text=path)

        if not valid:
            if not getattr(self, '_alerted_missing_fields', False):
                messagebox.showerror("禁止检测", "请先输入任务令、测试员工号，并设置保存路径！\n缺失项已标红提示。")
                self._alerted_missing_fields = True
                self.after(3000, lambda: setattr(self, '_alerted_missing_fields', False))
            if self.auto_trigger_on:
                self.var_auto_trigger.set(False)
                self.on_auto_switch()
            return False

        if self.cv_img is None or not self.test_rois:
            self._detect_abort_reason = "未加载图像或未绘制待测区"
            return False
        mark_note = "无Mark(未矫正)"
        try:
            # 兜底：UI已画Mark但引擎内无数据时，从模板标准图重建
            if not self.engine.marks and self.mark_boxes and self.template_img is not None:
                self.engine.set_marks(self.template_img, self.mark_boxes)

            # === Mark点对齐矫正（平移+旋转；匹配失败则中止，避免摆放偏差造成大面积误判NG） ===
            if self.engine.marks:
                ok_align, M, minfo = self.engine.estimate_alignment(self.cv_img, self.var_mark_exp.get())
                if not ok_align:
                    reason = "Mark点匹配失败：未在图像中找到Mark（摆放偏差过大/Mark被遮挡/光照变化），已中止本次检测以免误判NG"
                    self._detect_abort_reason = reason
                    logger.warning(f"{reason} | 匹配得分: {minfo.get('scores')}")
                    self.lbl_status.config(text=f"❌ {reason}")
                    if not self.current_sn and not self.auto_trigger_on:
                        messagebox.showwarning("检测中止", reason)
                    return False
                h_img, w_img = self.cv_img.shape[:2]
                logger.info(f"应用Mark点矫正: {minfo}")
                self.cv_img = cv2.warpAffine(self.cv_img, M, (w_img, h_img), borderValue=(255, 255, 255))
                self.canvas.swap_image(self.cv_img)
                mark_note = f"Mark矫正dx={minfo['dx']},dy={minfo['dy']}"
                if abs(minfo.get('angle', 0.0)) >= 0.1:
                    mark_note += f",rot={minfo['angle']}°"
            elif self.mark_boxes:
                logger.warning("已绘制Mark但缺少模板图像，无法重建Mark，本次未做位置矫正")

            res = self.engine.detect_batch_process(
                self.cv_img,
                self.test_rois,
                dist_thresh=self.var_dist_thresh.get(),
                pixel_size=self.var_pixel_size.get(),
                offset=(0, 0)
            )
            self.redraw_overlays()

            ok_cnt = sum(1 for r in res if r['type']=='product' and all(p['status']=='pass' for p in r['pins']))
            is_all_ok = (len(res) > 0 and ok_cnt == len(res))

            result_txt = f"检测完成 | 全部OK的产品数: {ok_cnt} / {len(res)} | {mark_note}"
            logger.info(result_txt)

            save_detection_result(
                self.cv_img,
                self.test_rois,
                self.engine.detect_results,
                is_all_ok,
                path,
                task,
                getattr(self, 'current_sn', ''),
                emp
            )
            self.update_task_stats(is_all_ok)

            # ===== 更新 NG 看板（携带任务令/员工号并加密持久化）及连续NG锁定检查 =====
            sn = (getattr(self, 'current_sn', '') or '').strip()
            if sn:
                if is_all_ok:
                    self.ng_board.mark_ok(sn)
                    self._last_sn_ng_count = 0
                else:
                    ng_count = self.ng_board.mark_ng(sn, reason="检测NG", task=task, emp=emp)
                    self._last_sn_ng_count = ng_count
                    if ng_count >= self.MAX_NG_LOCK_COUNT:
                        self.lock_interface({
                            "sn": sn,
                            "ng_count": ng_count,
                            "reason": f"同一 SN 连续测试 NG 达到 {ng_count} 次",
                            "task": task,
                            "emp": emp,
                            "time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        }, persist=True)
            # =======================================================================

            self.wait_remove = True
            self.last_move_check_time = time.time()

            if self.is_live:
                self.preview_live = False
                self.showing_result = True

                if is_all_ok:
                    self.lbl_status.config(text=result_txt + " [OK] 画面已定格，3秒后将自动恢复实时画面...")
                    self.after(3000, self.resume_live_ok_callback)
                else:
                    self.lbl_status.config(text=result_txt + " [NG] 发现不良，画面已永久定格。请人工处理，完毕后点击左侧'恢复实时'！")

            elif not getattr(self, 'current_sn', '') and not self.auto_trigger_on:
                self.lbl_status.config(text=result_txt + " (离线检测完毕)")

            return is_all_ok
        except Exception as e:
            logger.error(f"检测报错: {e}")
            messagebox.showerror("Err", str(e))
            return False

    def resume_live_ok_callback(self):
        if getattr(self, 'showing_result', False) and not self.preview_live:
            logger.info("3秒定格结束，自动恢复实时预览 (OK)")
            self.preview_live = True
            self.showing_result = False
            self.engine.detect_results = []
            self.redraw_overlays()
            self.lbl_status.config(text="已恢复实时预览，请将当前OK产品移走...")

    # ================= 鼠标事件 =================
    def _hit_test_adjust(self, img_x, img_y):
        """返回调整模式下光标处的可编辑框(先Pin后基准框)，无则None"""
        for item in self.engine.preview_results:
            tmpl_id = item['id']
            for idx, pin in enumerate(item['res']['pins']):
                x, y, w, h = pin
                if x <= img_x <= x + w and y <= img_y <= y + h:
                    return {'type': 'pin', 'tmpl_id': tmpl_id, 'pin_idx': idx}
        for item in self.engine.preview_results:
            metal_box = item['res'].get('metal_box')
            if metal_box:
                x, y, w, h = metal_box
                if x <= img_x <= x + w and y <= img_y <= y + h:
                    return {'type': 'metal', 'tmpl_id': item['id']}
        return None

    def _selected_matches(self, hit):
        s = self.adjust_selected
        if not s or not hit or s.get('type') != hit.get('type') or s.get('tmpl_id') != hit.get('tmpl_id'):
            return False
        if s.get('type') == 'pin':
            return s.get('pin_idx') == hit.get('pin_idx')
        return True

    def _focus_in_entry(self):
        """按键时焦点在输入框/文本框内 → 交由输入框处理，避免误删模板"""
        try:
            w = self.focus_get()
        except Exception:
            return False
        return isinstance(w, (tk.Entry, tk.Text, ttk.Entry))

    def _push_adjust_undo(self):
        """把当前模板状态压入撤销栈(首次真正拖动/删除前调用)"""
        snap = (copy.deepcopy(self.engine.templates),
                copy.deepcopy(self.engine.preview_results))
        self.adjust_undo_stack.append(snap)
        if len(self.adjust_undo_stack) > 50:
            del self.adjust_undo_stack[0]

    def on_double_click(self, e):
        """双击选中框(橙色高亮)；选中后才能拖动，单击不移动，防止误触"""
        if not self.adjust_mode:
            return
        img_x, img_y = self.canvas.canvas2img(e.x, e.y)
        hit = self._hit_test_adjust(img_x, img_y)
        self.adjust_selected = hit
        if hit:
            if hit['type'] == 'pin':
                self.lbl_status.config(
                    text=f"已选中 T{hit['tmpl_id']} Pin#{hit['pin_idx'] + 1}（橙色）：按住拖动 / Del删除 / Ctrl+Z撤销 / Esc取消")
            else:
                self.lbl_status.config(text="已选中基准框（橙色）：按住拖动 / Ctrl+Z撤销 / Esc取消（基准框不可删除）")
        else:
            self.lbl_status.config(text="未选中任何框")
        logger.info(f"调整模式双击选中: {hit}")
        self.redraw_overlays()

    def on_escape_key(self, e=None):
        if self.adjust_mode and self.adjust_selected:
            self.adjust_selected = None
            self.lbl_status.config(text="已取消选中")
            self.redraw_overlays()

    def on_undo(self, e=None):
        """Ctrl+Z：撤销上一步模板调整(拖动/删除)"""
        if self._focus_in_entry():
            return
        if not self.adjust_mode:
            return
        if not self.adjust_undo_stack:
            self.lbl_status.config(text="没有可撤销的操作")
            return
        templates, previews = self.adjust_undo_stack.pop()
        self.engine.templates = templates
        self.engine.preview_results = previews
        self.adjust_selected = None
        self.drag_info = None
        self.lbl_status.config(text="已撤销上一步操作（再按 Ctrl+Z 继续回退）")
        logger.info("调整模式撤销一步")
        self.redraw_overlays()

    def on_delete_key(self, e=None):
        """Del：删除选中的Pin框(基准框不可删)"""
        if self._focus_in_entry():
            return
        if not self.adjust_mode or not self.adjust_selected:
            return
        sel = self.adjust_selected
        if sel.get('type') != 'pin':
            self.lbl_status.config(text="基准框不可删除（如需修改请退出调整模式重新生成模板）")
            return
        self._push_adjust_undo()
        tid, idx = sel['tmpl_id'], sel['pin_idx']
        for item in self.engine.preview_results:
            if item['id'] == tid:
                if idx < len(item['res']['pins']):
                    item['res']['pins'].pop(idx)
                break
        tdata = self.engine.templates.get(tid)
        if tdata and idx < len(tdata.get('pin_vectors', [])):
            tdata['pin_vectors'].pop(idx)
        self.adjust_selected = None
        self.lbl_status.config(text=f"已删除 T{tid} Pin#{idx + 1}（Ctrl+Z 可撤销）")
        logger.info(f"调整模式删除Pin: T{tid} #{idx + 1}")
        self.redraw_overlays()

    def on_down(self, e):
        if self.adjust_mode:
            img_x, img_y = self.canvas.canvas2img(e.x, e.y)
            hit = self._hit_test_adjust(img_x, img_y)
            # 只有双击选中后的框才能拖动；单击不移动，防止误触
            if hit and self._selected_matches(hit):
                self.drag_info = {
                    'type': hit['type'],
                    'tmpl_id': hit['tmpl_id'],
                    'start_img': (img_x, img_y),
                    'undo_pending': True,  # 首次真正移动时才压撤销栈
                }
                if hit['type'] == 'pin':
                    idx = hit['pin_idx']
                    self.drag_info['pin_idx'] = idx
                    for item in self.engine.preview_results:
                        if item['id'] == hit['tmpl_id']:
                            self.drag_info['orig_box'] = item['res']['pins'][idx]
                            break
                    self.drag_info['orig_vec'] = self.engine.templates[hit['tmpl_id']]['pin_vectors'][idx]['vec']
                else:
                    for item in self.engine.preview_results:
                        if item['id'] == hit['tmpl_id']:
                            self.drag_info['orig_metal'] = item['res'].get('metal_box')
                            break
                    self.drag_info['orig_ref_center'] = self.engine.templates[hit['tmpl_id']]['ref_frame_center']
                return
            if hit:
                self.lbl_status.config(text="请先双击选中该框（变色）再拖动 —— 防止误触")
                self.drag_info = None
                return
            # 点击空白处：取消选中
            if self.adjust_selected:
                self.adjust_selected = None
                self.lbl_status.config(text="已取消选中")
                self.redraw_overlays()
            self.drag_info = None
            return

        if not self.draw_mode: return
        self.rect_start = self.canvas.canvas2img(e.x, e.y)
        color = "cyan" if "1" in self.draw_mode else "orange"
        if self.draw_mode == 'mark': color = "purple"
        self.temp_rect_id = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=color, width=2, dash=(2,2), tags="overlay")

    def on_drag(self, e):
        if self.adjust_mode and self.drag_info:
            if self.drag_info.pop('undo_pending', False):
                self._push_adjust_undo()  # 首次真正移动时才记录，避免空按污染撤销栈
            img_x, img_y = self.canvas.canvas2img(e.x, e.y)
            dx = img_x - self.drag_info['start_img'][0]
            dy = img_y - self.drag_info['start_img'][1]

            if self.drag_info['type'] == 'pin':
                tmpl_id = self.drag_info['tmpl_id']
                idx = self.drag_info['pin_idx']
                orig_box = self.drag_info['orig_box']
                new_x = orig_box[0] + dx
                new_y = orig_box[1] + dy
                new_w, new_h = orig_box[2], orig_box[3]

                for item in self.engine.preview_results:
                    if item['id'] == tmpl_id:
                        item['res']['pins'][idx] = (new_x, new_y, new_w, new_h)
                        break

                ref_center = self.engine.templates[tmpl_id]['ref_frame_center']
                new_vec = (new_x + new_w/2 - ref_center[0], new_y + new_h/2 - ref_center[1])
                self.engine.templates[tmpl_id]['pin_vectors'][idx]['vec'] = new_vec

            elif self.drag_info['type'] == 'metal':
                tmpl_id = self.drag_info['tmpl_id']
                orig_metal = self.drag_info['orig_metal']
                new_x = orig_metal[0] + dx
                new_y = orig_metal[1] + dy
                new_w, new_h = orig_metal[2], orig_metal[3]
                new_ref_center = (new_x + new_w/2, new_y + new_h/2)

                for item in self.engine.preview_results:
                    if item['id'] == tmpl_id:
                        item['res']['metal_box'] = (new_x, new_y, new_w, new_h)
                        h_img, w_img = self.cv_img.shape[:2]
                        min_x, min_y = new_x, new_y
                        max_x, max_y = new_x + new_w, new_y + new_h
                        item['res']['dashed_lines'] = [
                            (min_x, 0, min_x, h_img),
                            (max_x, 0, max_x, h_img),
                            (0, min_y, w_img, min_y),
                            (0, max_y, w_img, max_y)
                        ]
                        item['res']['ref_center'] = new_ref_center
                        for i, vec_data in enumerate(self.engine.templates[tmpl_id]['pin_vectors']):
                            vx, vy = vec_data['vec']
                            w_pin, h_pin = vec_data['size']
                            pin_x = new_ref_center[0] + vx - w_pin/2
                            pin_y = new_ref_center[1] + vy - h_pin/2
                            item['res']['pins'][i] = (int(pin_x), int(pin_y), int(w_pin), int(h_pin))
                        break

                self.engine.templates[tmpl_id]['ref_frame_center'] = new_ref_center

            self.redraw_overlays()
            return

        if self.temp_rect_id:
            x0, y0 = self.canvas.img2canvas(*self.rect_start)
            self.canvas.coords(self.temp_rect_id, x0, y0, e.x, e.y)

    def on_up(self, e):
        if self.adjust_mode and self.drag_info:
            self.drag_info = None
            return

        if not self.temp_rect_id: return
        self.canvas.delete(self.temp_rect_id); self.temp_rect_id = None

        end = self.canvas.canvas2img(e.x, e.y)
        x, y = min(self.rect_start[0], end[0]), min(self.rect_start[1], end[1])
        w, h = abs(end[0]-self.rect_start[0]), abs(end[1]-self.rect_start[1])
        if w<5 or h<5: return

        tab = self.sidebar.index("current")
        if tab == 0:
            if self.draw_mode in self.tmpl_boxes:
                self.tmpl_boxes[self.draw_mode].append((x, y, w, h))
            elif self.draw_mode == 'mark':
                if len(self.mark_boxes) >= 3: messagebox.showwarning("提示", "最多只能绘制3个Mark点！")
                else:
                    self.mark_boxes.append((x, y, w, h))
                    self._sync_marks_from_ui()
        elif tab == 1:
            if self.draw_mode == 'test_roi_1': self.test_rois.append((x, y, w, h, '1'))
            elif self.draw_mode == 'test_roi_2': self.test_rois.append((x, y, w, h, '2'))

        self.redraw_overlays()

    def redraw_overlays(self, e=None):
        self.canvas.delete("overlay")
        tab = self.sidebar.index("current")

        if tab == 0:
            for b in self.tmpl_boxes['frame_1']: self._rect(b, "blue", 1)
            for b in self.tmpl_boxes['pin_1']: self._rect(b, "green", 1)
            for b in self.tmpl_boxes['frame_2']: self._rect(b, "orange", 1)
            for b in self.tmpl_boxes['pin_2']: self._rect(b, "yellow", 1)
            for b in self.mark_boxes:
                self._rect(b, "purple", 2)
                self._text(b[0], b[1]-15, "Mark", "purple")

            for item in self.engine.preview_results:
                is_t1 = (item['id'] == '1')
                col_frame = "magenta" if is_t1 else "cyan"
                col_pin = "lime" if is_t1 else "gold"
                res = item['res']
                sel = self.adjust_selected
                for idx, p in enumerate(res['pins']):
                    if sel and sel.get('type') == 'pin' and sel.get('tmpl_id') == item['id'] and sel.get('pin_idx') == idx:
                        self._rect(p, "#FF8C00", 3)  # 选中：橙色高亮
                        self._text(p[0], p[1] - 15, "已选中", "#FF8C00")
                    else:
                        self._rect(p, col_pin, 2)
                for l in res['dashed_lines']:
                    p1 = self.canvas.img2canvas(l[0], l[1]); p2 = self.canvas.img2canvas(l[2], l[3])
                    self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill=col_frame, dash=(4,4), tags="overlay")
                metal_box = res.get('metal_box')
                if metal_box:
                    if sel and sel.get('type') == 'metal' and sel.get('tmpl_id') == item['id']:
                        self._rect(metal_box, "#FF8C00", 3, dash=(4,4))  # 选中：橙色高亮
                        self._text(metal_box[0], metal_box[1] - 15, "已选中", "#FF8C00")
                    else:
                        self._rect(metal_box, "yellow", 2, dash=(4,4))

        elif tab == 1:
            for (x,y,w,h,tid) in self.test_rois:
                color = "cyan" if tid=='1' else "magenta"
                self._rect((x,y,w,h), color, 1, dash=(4,4))
                self._text(x, y, f"T{tid}", color)

            for res in self.engine.detect_results:
                if res['type'] == 'error' or res['type'] == 'frame_fail':
                    self._rect(res['box'], "red", 2)
                    self._text(res['box'][0], res['box'][1], "Fail", "red")
                elif res['type'] == 'product':
                    self._rect(res['frame_box'], "blue", 1)
                    for p in res['pins']:
                        c = "lime" if p['status']=='pass' else "red"
                        self._rect(p['pred_box'], "yellow", 1, dash=(2,2))
                        if p['actual_box']:
                            self._rect(p['actual_box'], c, 2)
                            self._text(p['actual_box'][0], p['actual_box'][1]-10, f"{p['dist']:.1f}um", c)
                        else:
                            self._text(p['pred_box'][0], p['pred_box'][1], "Lost", "red")

    def _rect(self, b, c, w, dash=None):
        x,y,w_b,h_b = b
        c1 = self.canvas.img2canvas(x, y); c2 = self.canvas.img2canvas(x+w_b, y+h_b)
        self.canvas.create_rectangle(c1[0], c1[1], c2[0], c2[1], outline=c, width=w, dash=dash, tags="overlay")

    def _text(self, x, y, txt, c):
        cx, cy = self.canvas.img2canvas(x, y)
        self.canvas.create_text(cx, cy, text=txt, fill=c, anchor="sw", font=("Arial", 10, "bold"), tags="overlay")

    def on_closing(self):
        if self.is_locked:
            logger.warning("界面处于锁定状态，程序退出（下次启动将保持锁定）")
        logger.info("程序准备退出")
        if hasattr(self, 'cap') and self.cap: self.cap.release()
        self.destroy()


if __name__ == "__main__":
    app = ModernUI()
    app.mainloop()