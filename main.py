# 主 UI 文件（替换原 `import tkinter as tk.py` 的同名文件）
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
import os
import sys
import copy
import time
import json
import logging
from datetime import datetime

# 初始化全局日志系统（锚定到程序所在目录，避免从其他工作目录启动时日志分散）
_APP_DIR = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
log_filename = os.path.join(_APP_DIR, f"pintest_{datetime.now().strftime('%Y%m%d')}.log")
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
        self.raw_detect_img = None
        self.last_mark_info = None
        self._cam_after_id = None
        self._resume_after_id = None
        self._params_dirty = False
        self._syncing_params = False
        self._live_edge_preview = []
        self.draw_mode = None
        self.rect_start = None
        self.temp_rect_id = None

        self.tmpl_boxes = {'frame_1': [], 'pin_1': [], 'frame_2': [], 'pin_2': []}
        self.mark_boxes = []
        self._tmpl_undo_stack = []
        self._roi_undo_stack = []
        self._auto_generated_rois = set()
        self.selected_box = None

        self.test_img_list = []
        self.curr_idx = -1
        self.test_rois = []

        self.var_preview_type = tk.StringVar(value="none")   # none / edge / pin / tophat
        self.var_locate_mode = tk.StringVar(value="edge")    # edge / mark_only / pin_grid / auto_cavity
        self.var_grid_angle_refine = tk.BooleanVar(value=True)
        self.var_channel_mode = tk.StringVar(value="auto")   # auto / gray / g / b / r
        self.var_pin_health_check = tk.BooleanVar(value=True)
        self.var_rect_view = tk.BooleanVar(value=True)
        self._active_rect_res = None
        self._ng_crop_refs = []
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
        self.bind('<Control-z>', self._on_key_undo)
        self.bind('<Control-Z>', self._on_key_undo)
        self.bind('<Delete>', self._on_key_delete)
        self.bind('<BackSpace>', self._on_key_delete)
        self.bind('<Escape>', self._on_key_escape)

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
        self.canvas.pack(side="top", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_down)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_up)

        # ===== 底部 NG 弯针局部放大特写条（仅出现 NG 针时自动展开） =====
        self.ng_crop_strip = tk.Frame(
            canvas_wrap,
            bg="#1B1318",
            highlightthickness=1,
            highlightbackground="#7F1D1D",
        )
        strip_hdr = tk.Frame(self.ng_crop_strip, bg="#2A161C")
        strip_hdr.pack(fill="x")
        self.lbl_ng_strip_title = tk.Label(
            strip_hdr,
            text="NG 针局部放大特写（点击卡片定位）",
            bg="#2A161C",
            fg="#FCA5A5",
            font=(ff, 9, "bold"),
            padx=10,
            pady=3,
        )
        self.lbl_ng_strip_title.pack(side="left")
        tk.Button(
            strip_hdr,
            text="✕ 收起",
            bg="#451D22",
            fg="#FCA5A5",
            relief="flat",
            font=(ff, 8),
            padx=8,
            pady=1,
            cursor="hand2",
            command=self._hide_ng_crop_strip,
        ).pack(side="right", padx=6, pady=2)
        self.ng_crop_cards_frame = tk.Frame(self.ng_crop_strip, bg="#1B1318")
        self.ng_crop_cards_frame.pack(fill="x", padx=6, pady=6)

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
        self.btn_frame_1 = ttk.Button(row1, text="🖊️ 基准框 [1]", command=lambda: self.set_mode('frame_1'))
        self.btn_frame_1.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.btn_pin_1 = ttk.Button(row1, text="🖊️ Pin区 [1]", command=lambda: self.set_mode('pin_1'))
        self.btn_pin_1.pack(side="left", fill="x", expand=True, padx=(3, 0))

        lf2 = ttk.LabelFrame(f, text=" 模板 2 (橙/黄) ")
        lf2.pack(fill="x", pady=4)
        row2 = tk.Frame(lf2, bg=THEME["bg_card"])
        row2.pack(fill="x", padx=6, pady=6)
        self.btn_frame_2 = ttk.Button(row2, text="🖊️ 基准框 [2]", command=lambda: self.set_mode('frame_2'))
        self.btn_frame_2.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.btn_pin_2 = ttk.Button(row2, text="🖊️ Pin区 [2]", command=lambda: self.set_mode('pin_2'))
        self.btn_pin_2.pack(side="left", fill="x", expand=True, padx=(3, 0))

        lf3 = ttk.LabelFrame(f, text=" 定位矫正 (Mark点) ")
        lf3.pack(fill="x", pady=4)
        row3 = tk.Frame(lf3, bg=THEME["bg_card"])
        row3.pack(fill="x", padx=6, pady=6)
        ttk.Button(row3, text="🖊️ 绘制Mark", command=lambda: self.set_mode('mark')).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(row3, text="🗑️ 撤销Mark", style="Danger.TButton", command=self.delete_last_mark).pack(side="left", fill="x", expand=True, padx=(3, 0))

        edit_row = tk.Frame(f, bg=THEME["bg_sidebar"])
        edit_row.pack(fill="x", pady=(6, 4))
        ttk.Button(edit_row, text="🖱️ 选中", command=lambda: self.set_mode(None)).pack(side="left", fill="x", expand=True, padx=(0, 2))
        ttk.Button(edit_row, text="↩ 撤销", command=self.undo_last_box).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(edit_row, text="✖ 删选中", style="Danger.TButton", command=self.delete_selected_box).pack(side="left", fill="x", expand=True, padx=(2, 0))

        ttk.Button(f, text="🗑️ 清除所有画框", style="Danger.TButton", command=self.clear_tmpl_boxes).pack(fill="x", pady=(0, 8))

        param_card = ttk.LabelFrame(f, text=" 定位模式与阈值参数 ")
        param_card.pack(fill="x", pady=4)
        pc = tk.Frame(param_card, bg=THEME["bg_card"])
        pc.pack(fill="x", padx=8, pady=6)

        # 定位模式选择（与检测页共享 self.var_locate_mode）
        ttk.Label(pc, text="定位模式:", style="Muted.TLabel").pack(anchor="w")
        lm_row1 = tk.Frame(pc, bg=THEME["bg_card"])
        lm_row1.pack(fill="x", pady=(2, 1))
        ttk.Radiobutton(
            lm_row1, text="Mark+找边", value="edge",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            lm_row1, text="纯Mark", value="mark_only",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left")

        lm_row2 = tk.Frame(pc, bg=THEME["bg_card"])
        lm_row2.pack(fill="x", pady=(1, 2))
        ttk.Radiobutton(
            lm_row2, text="粗针网格", value="pin_grid",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            lm_row2, text="自动找腔 ★", value="auto_cavity",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left")

        ttk.Checkbutton(
            pc,
            text="全针内点精定角（防单侧杠杆）",
            variable=self.var_grid_angle_refine,
            command=self._on_param_slider_changed,
        ).pack(anchor="w", pady=(2, 1))

        ttk.Checkbutton(
            pc,
            text="自动找腔：针尖健康检测（暗弱疑弯/面积异常）",
            variable=self.var_pin_health_check,
            command=self._on_param_slider_changed,
        ).pack(anchor="w", pady=(1, 2))

        ch_row = tk.Frame(pc, bg=THEME["bg_card"])
        ch_row.pack(fill="x", pady=(1, 4))
        ttk.Label(ch_row, text="通道:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        for ch_lbl, ch_val in (("自动", "auto"), ("灰度", "gray"), ("G", "g"), ("B", "b"), ("R", "r")):
            ttk.Radiobutton(
                ch_row, text=ch_lbl, value=ch_val,
                variable=self.var_channel_mode, command=self._on_param_slider_changed
            ).pack(side="left", padx=(0, 4))

        ttk.Separator(pc, orient="horizontal").pack(fill="x", pady=(0, 4))

        # 找边独立参数
        self.s_edge_thresh = make_styled_scale(pc, from_=0, to=255, label="找边阈值 (暗壳体 0-255)", command=self._on_param_slider_changed)
        self.s_edge_thresh.set(80)
        self.s_edge_thresh.pack(fill="x", pady=2)

        self.s_edge_min_len = make_styled_scale(pc, from_=1, to=200, label="找边最小连续限制 (px)", command=self._on_param_slider_changed)
        self.s_edge_min_len.set(20)
        self.s_edge_min_len.pack(fill="x", pady=2)

        ttk.Separator(pc, orient="horizontal").pack(fill="x", pady=4)

        # Pin 独立参数
        self.s_min = make_styled_scale(pc, from_=0, to=255, label="Pin 阈值下限 (Min 0-255)", command=self._on_param_slider_changed)
        self.s_min.set(80)
        self.s_min.pack(fill="x", pady=2)

        self.s_max = make_styled_scale(pc, from_=0, to=255, label="Pin 阈值上限 (Max 0-255)", command=self._on_param_slider_changed)
        self.s_max.set(255)
        self.s_max.pack(fill="x", pady=2)

        # 独立「粗/细针面积阈值」调整块（过滤粗针侧面反光、适配高分辨率大图）
        self.area_block = tk.Frame(
            pc, bg=THEME["bg_input"],
            highlightbackground=THEME["border"], highlightthickness=1,
            padx=6, pady=5,
        )
        self.area_block.pack(fill="x", pady=(5, 3))
        tk.Label(
            self.area_block, text="面积阈值调整 (px² · 粗/细针分离)",
            bg=THEME["bg_input"], fg=THEME["accent"],
            font=(THEME["font_family"], 8, "bold"),
        ).pack(anchor="w", pady=(0, 3))

        self.var_fine_area = tk.StringVar(value="10")
        fine_hdr = tk.Frame(self.area_block, bg=THEME["bg_input"])
        fine_hdr.pack(fill="x")
        self.lbl_fine_area = tk.Label(
            fine_hdr, text="细针/Pin 最小面积:",
            bg=THEME["bg_input"], fg=THEME["fg_primary"],
            font=(THEME["font_family"], 8),
        )
        self.lbl_fine_area.pack(side="left")
        self.ent_fine_area = ttk.Entry(fine_hdr, textvariable=self.var_fine_area, width=6, justify="right")
        self.ent_fine_area.pack(side="right")
        self.ent_fine_area.bind("<Return>", lambda e: self._apply_area_entry("fine"))
        self.ent_fine_area.bind("<FocusOut>", lambda e: self._apply_area_entry("fine"))

        self.s_area = make_styled_scale(
            self.area_block, from_=1, to=500, showvalue=False,
            bg=THEME["bg_input"], troughcolor=THEME["bg_card"],
            command=self._on_fine_area_scale,
        )
        self.s_area.set(10)
        self.s_area.pack(fill="x", pady=(1, 4))

        self.var_coarse_area = tk.StringVar(value="0")
        coarse_hdr = tk.Frame(self.area_block, bg=THEME["bg_input"])
        coarse_hdr.pack(fill="x")
        self.lbl_coarse_area = tk.Label(
            coarse_hdr, text="粗针最小面积 (0=自动):",
            bg=THEME["bg_input"], fg=THEME["fg_primary"],
            font=(THEME["font_family"], 8),
        )
        self.lbl_coarse_area.pack(side="left")
        self.ent_coarse_area = ttk.Entry(coarse_hdr, textvariable=self.var_coarse_area, width=6, justify="right")
        self.ent_coarse_area.pack(side="right")
        self.ent_coarse_area.bind("<Return>", lambda e: self._apply_area_entry("coarse"))
        self.ent_coarse_area.bind("<FocusOut>", lambda e: self._apply_area_entry("coarse"))

        self.s_coarse_area = make_styled_scale(
            self.area_block, from_=0, to=3000, showvalue=False,
            bg=THEME["bg_input"], troughcolor=THEME["bg_card"],
            command=self._on_coarse_area_scale,
        )
        self.s_coarse_area.set(0)
        self.s_coarse_area.pack(fill="x", pady=(1, 2))

        self.lbl_area_stats = tk.Label(
            self.area_block,
            text="💡 调大粗针下限可剔除粗针侧面反光（支持直接输入更大数值）",
            bg=THEME["bg_input"], fg=THEME["fg_muted"],
            font=(THEME["font_family"], 7), wraplength=215, justify="left",
        )
        self.lbl_area_stats.pack(anchor="w", pady=(2, 0))
        self._params_dirty = False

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

        ttk.Label(pc, text="增强/二值化预览:", style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
        pv_row = tk.Frame(pc, bg=THEME["bg_card"])
        pv_row.pack(fill="x", pady=(2, 2))
        ttk.Radiobutton(pv_row, text="原图", value="none", variable=self.var_preview_type, command=self.upd_view).pack(side="left", padx=(0, 4))
        ttk.Radiobutton(pv_row, text="找边", value="edge", variable=self.var_preview_type, command=self.upd_view).pack(side="left", padx=(0, 4))
        ttk.Radiobutton(pv_row, text="Pin", value="pin", variable=self.var_preview_type, command=self.upd_view).pack(side="left", padx=(0, 4))
        ttk.Radiobutton(pv_row, text="Top-Hat", value="tophat", variable=self.var_preview_type, command=self.upd_view).pack(side="left")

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

        ttk.Button(f, text="📏 网格一键等距化", command=self.equalize_grid_templates).pack(fill="x", pady=(0, 4))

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

        # 定位与自动触发卡片
        auto_lf = ttk.LabelFrame(f, text=" 定位模式与自动触发 (Mark) ")
        auto_lf.pack(fill="x", pady=5)
        ac = tk.Frame(auto_lf, bg=THEME["bg_card"])
        ac.pack(fill="x", padx=6, pady=6)

        lm_det1 = tk.Frame(ac, bg=THEME["bg_card"])
        lm_det1.pack(fill="x", pady=(0, 1))
        ttk.Radiobutton(
            lm_det1, text="Mark+找边", value="edge",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            lm_det1, text="纯Mark", value="mark_only",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left")

        lm_det2 = tk.Frame(ac, bg=THEME["bg_card"])
        lm_det2.pack(fill="x", pady=(1, 4))
        ttk.Radiobutton(
            lm_det2, text="粗针网格", value="pin_grid",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            lm_det2, text="自动找腔 ★", value="auto_cavity",
            variable=self.var_locate_mode, command=self._on_locate_mode_changed
        ).pack(side="left")

        self.var_auto_trigger = tk.BooleanVar(value=False)
        self.chk_auto = ttk.Checkbutton(ac, text="勾选开启自动检测", variable=self.var_auto_trigger, command=self.on_auto_switch)
        self.chk_auto.pack(anchor="w", pady=(0, 4))

        self.var_delay = tk.DoubleVar(value=0.5)
        make_styled_scale(ac, from_=0, to=10, resolution=0.1, label="匹配后延迟触发 (0-10s)", variable=self.var_delay).pack(fill="x", pady=2)

        self.var_mark_exp = tk.IntVar(value=100)
        make_styled_scale(ac, from_=0, to=500, label="Mark点搜索外扩 (0-500%)", variable=self.var_mark_exp).pack(fill="x", pady=2)

        self.lbl_mark_status = tk.Label(
            ac,
            text="Mark状态: 未配置（无位置矫正）",
            bg=THEME["bg_card"],
            fg=THEME["fg_muted"],
            font=(THEME["font_family"], 8),
            anchor="w",
            wraplength=280,
            justify="left",
        )
        self.lbl_mark_status.pack(fill="x", pady=(4, 0))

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

        r3 = tk.Frame(rc, bg=THEME["bg_card"])
        r3.pack(fill="x", pady=(0, 4))
        ttk.Button(r3, text="🖱️ 选中", command=lambda: self.set_mode(None)).pack(side="left", fill="x", expand=True, padx=(0, 2))
        ttk.Button(r3, text="↩ 撤销", command=self.undo_last_box).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(r3, text="✖ 删选中", style="Danger.TButton", command=self.delete_selected_box).pack(side="left", fill="x", expand=True, padx=(2, 0))

        ttk.Button(rc, text="🗑️ 清除当前检测框", style="Danger.TButton", command=self.clear_test_boxes).pack(fill="x")

        ttk.Button(f, text="▶ 开始手动检测", style="Success.TButton", command=self.run_detection).pack(fill="x", pady=(10, 4))

        view_row = tk.Frame(f, bg=THEME["bg_sidebar"])
        view_row.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            view_row,
            text="自动放大旋正腔体",
            variable=self.var_rect_view,
            command=self._apply_detect_view_mode,
        ).pack(side="left")
        ttk.Button(
            view_row,
            text="🔄 全图/腔体",
            width=11,
            command=self._toggle_rect_view,
        ).pack(side="right")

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
            has_grid = any(item['res'].get('is_pin_grid') for item in self.engine.preview_results)
            if has_grid:
                self.lbl_status.config(text="网格微调已开启：可拖动 整行(R) / 整列(C) / 单个交点Pin / 整片网格。")
            else:
                self.lbl_status.config(text="调整模式已开启：拖动虚线框或Pin框进行微调。")
            logger.info("调整模式开启")
            self.redraw_overlays()

    def equalize_grid_templates(self):
        msgs = []
        for tid in ('1', '2'):
            tmpl = self.engine.templates.get(tid)
            if isinstance(tmpl, dict) and tmpl.get('grid'):
                ok, msg = self.engine.equalize_template_grid(tid)
                if ok:
                    msgs.append(msg)
        if not msgs:
            messagebox.showinfo("提示", "当前没有已生成的网格模板。请先切换到「粗针网格」或「自动找腔」模式并生成模板预览。")
            return
        self.redraw_overlays()
        self.lbl_status.config(text=" | ".join(msgs))

    def exit_adjust_mode(self):
        if self.adjust_mode:
            self.adjust_mode = False
            self.btn_adjust.config(text="🔧 调整模板 (关闭)", bg=THEME["bg_btn"], fg=THEME["fg_primary"])
            self.lbl_status.config(text="调整模式已关闭。")
            self.drag_info = None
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
            self._cancel_camera_loop()
            self.update_camera()
        else:
            if not self.preview_live:
                logger.info("人工操作: 恢复相机实时预览")
                self._cancel_resume_timer()
                self.preview_live = True
                self.showing_result = False
                self.raw_detect_img = None
                self.last_mark_info = None
                self.engine.detect_results = []
                self._update_mark_status_label()
                self.redraw_overlays()
                self.lbl_status.config(text="已手动恢复实时预览。等待产品...")
                self.wait_remove = True
            else:
                logger.info("关闭相机")
                self.is_live = False
                self._cancel_camera_loop()
                self._cancel_resume_timer()
                if self.cap: self.cap.release()
                self.btn_cam.config(text="打开相机")
                self._update_mode_badge("● 相机未连接", THEME["fg_secondary"], "#262C38")
                self.lbl_status.config(text="相机已关闭")

    def _cancel_camera_loop(self):
        if getattr(self, '_cam_after_id', None) is not None:
            try:
                self.after_cancel(self._cam_after_id)
            except Exception:
                pass
            self._cam_after_id = None

    def _cancel_resume_timer(self):
        if getattr(self, '_resume_after_id', None) is not None:
            try:
                self.after_cancel(self._resume_after_id)
            except Exception:
                pass
            self._resume_after_id = None

    def update_camera(self):
        self._cam_after_id = None
        if self.is_live and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.latest_frame = frame

                is_auto_cav = (self.var_locate_mode.get() == 'auto_cavity')
                ref_cav_tmpl = None
                if is_auto_cav:
                    td = self.engine.templates.get('1') or self.engine.templates.get('2')
                    if isinstance(td, dict):
                        ref_cav_tmpl = td.get('cavity_pose')
                can_auto_watch = (is_auto_cav and ref_cav_tmpl is not None) or bool(self.engine.marks)

                if getattr(self, 'wait_remove', False) and can_auto_watch:
                    now = time.time()
                    if now - getattr(self, 'last_move_check_time', 0) >= 0.5:
                        self.last_move_check_time = now
                        if is_auto_cav and ref_cav_tmpl is not None:
                            matched = self.engine.find_complete_cavity(
                                frame, tmpl_cavity=ref_cav_tmpl, channel_mode=self.var_channel_mode.get()
                            ) is not None
                        else:
                            matched, _ = self.engine.match_marks(frame, self.var_mark_exp.get())
                        if not matched:
                            logger.info("工件已移出视野，清除结果并重置触发状态")
                            self.wait_remove = False

                            if self.preview_live:
                                self.showing_result = False
                                self.last_mark_info = None
                                self._active_rect_res = None
                                self.engine.detect_results = []
                                self._hide_ng_crop_strip()
                                self._update_mark_status_label()
                                self.redraw_overlays()

                            self.lbl_status.config(text="工件已移走，等待下一个产品...")

                            if self.auto_trigger_on:
                                self.trigger_cooldown = False

                elif not self.is_locked and self.auto_trigger_on and can_auto_watch and not getattr(self, 'showing_result', False) and not getattr(self, 'wait_remove', False):
                    now = time.time()
                    if now - self.last_check_time >= 1.0:
                        self.last_check_time = now
                        if not self.trigger_waiting and not self.trigger_cooldown:
                            if is_auto_cav and ref_cav_tmpl is not None:
                                matched = self.engine.find_complete_cavity(
                                    frame, tmpl_cavity=ref_cav_tmpl, channel_mode=self.var_channel_mode.get()
                                ) is not None
                                trig_name = "完整腔体"
                            else:
                                matched, _ = self.engine.match_marks(frame, self.var_mark_exp.get())
                                trig_name = "Mark"
                            if matched:
                                logger.info(f"{trig_name}匹配成功，准备延迟触发")
                                self.trigger_waiting = True
                                delay_ms = int(self.var_delay.get() * 1000)
                                self.lbl_status.config(text=f"检测到{trig_name}，延迟 {delay_ms/1000.0}秒后检测...")
                                self.after(delay_ms, self.do_auto_trigger)

                if self.preview_live:
                    self.cv_img = frame.copy()
                    self.raw_detect_img = None
                    self.canvas.swap_image(self.cv_img)

        if self.is_live:
            self._cam_after_id = self.after(30, self.update_camera)

    def do_auto_trigger(self):
        if self.is_locked or not self.auto_trigger_on:
            self.trigger_waiting = False
            return

        self.capture_image(skip_detect=True)
        if self.cv_img is not None:
            logger.info("执行自动触发检测...")
            self.run_detection()

        self.trigger_waiting = False
        self.trigger_cooldown = True

    def capture_image(self, event=None, skip_detect=False):
        if self.is_locked:
            return
        if self.latest_frame is None:
            messagebox.showwarning("提示", "当前没有图像，请先加载图片或打开相机")
            return

        self.cv_img = self.latest_frame.copy()
        self.raw_detect_img = self.cv_img.copy()
        self.last_mark_info = None

        if self.sidebar.index("current") == 0:
            if self.is_live: self.preview_live = False
            self.lbl_status.config(text="已手动取图，预览画面已锁定（点击相机按钮恢复）。")

        self.canvas.load_image(self.cv_img)
        self.redraw_overlays()

        if self.sidebar.index("current") == 1 and not self.auto_trigger_on and not skip_detect:
            self.run_detection()

    # ================= 程序/模板存取 =================
    def _update_mark_status_label(self, mark_info=None):
        lbl = getattr(self, 'lbl_mark_status', None)
        if not lbl:
            return
        if mark_info is None:
            cnt = len(self.engine.marks)
            if cnt > 0:
                mode_txt = "平移+旋转" if cnt >= 2 else "平移"
                lbl.config(
                    text=f"Mark状态: 已加载 {cnt} 个（检测时自动{mode_txt}矫正）",
                    fg="#A78BFA",
                )
            else:
                lbl.config(text="Mark状态: 未配置（无位置矫正）", fg=THEME["fg_muted"])
            return

        status = mark_info.get('status')
        if status == 'ok':
            lbl.config(text=f"Mark✓ {mark_info.get('message', '')}", fg="#34D399")
        elif status == 'failed':
            lbl.config(text=f"Mark✗ {mark_info.get('message', '匹配失败')}（未矫正）", fg="#F87171")
        else:
            lbl.config(text="Mark状态: 未配置（无位置矫正）", fg=THEME["fg_muted"])

    def _get_current_algo_params(self):
        edge_t = int(self.s_edge_thresh.get())
        p_min = int(self.s_min.get())
        p_max = int(self.s_max.get())
        if p_min > p_max:
            p_min, p_max = p_max, p_min
        raw_mode = self.var_locate_mode.get()
        mode = raw_mode if raw_mode in ('mark_only', 'pin_grid', 'auto_cavity') else 'edge'
        raw_ch = str(self.var_channel_mode.get()).lower() if hasattr(self, 'var_channel_mode') else 'auto'
        ch_mode = raw_ch if raw_ch in ('auto', 'gray', 'g', 'b', 'r') else 'auto'
        fine_min = int(self.s_area.get())
        if hasattr(self, 'var_fine_area'):
            try:
                fine_min = max(1, int(round(float(self.var_fine_area.get().strip()))))
            except Exception:
                pass
        coarse_min = int(self.s_coarse_area.get()) if hasattr(self, 's_coarse_area') else 0
        if hasattr(self, 'var_coarse_area'):
            try:
                coarse_min = max(0, int(round(float(self.var_coarse_area.get().strip()))))
            except Exception:
                pass
        return {
            "edge_thresh": edge_t,
            "pin_thresh_min": p_min,
            "pin_thresh_max": p_max,
            # 保留旧键名以向后兼容旧版模板/程序文件
            "thresh_min": p_min,
            "thresh_max": p_max,
            "area_min": fine_min,
            "coarse_area_min": coarse_min,
            "edge_min_len": int(self.s_edge_min_len.get()),
            "locate_mode": mode,
            "grid_angle_refine": bool(self.var_grid_angle_refine.get()) if hasattr(self, 'var_grid_angle_refine') else True,
            "channel_mode": ch_mode,
            "pin_health_check": bool(self.var_pin_health_check.get()) if hasattr(self, 'var_pin_health_check') else True,
        }

    def _refresh_mode_button_labels(self):
        mode = self.var_locate_mode.get()
        if hasattr(self, 'btn_frame_1'):
            if mode == 'pin_grid':
                self.btn_frame_1.config(text="🖊️ 粗针Mark [1]")
                self.btn_pin_1.config(text="🖊️ 细针检测区 [1]")
                self.btn_frame_2.config(text="🖊️ 粗针Mark [2]")
                self.btn_pin_2.config(text="🖊️ 细针检测区 [2]")
            elif mode == 'auto_cavity':
                self.btn_frame_1.config(text="🖊️ 粗针(可选)[1]")
                self.btn_pin_1.config(text="🖊️ Pin区(可选)[1]")
                self.btn_frame_2.config(text="🖊️ 粗针(可选)[2]")
                self.btn_pin_2.config(text="🖊️ Pin区(可选)[2]")
            else:
                self.btn_frame_1.config(text="🖊️ 基准框 [1]")
                self.btn_pin_1.config(text="🖊️ Pin区 [1]")
                self.btn_frame_2.config(text="🖊️ 基准框 [2]")
                self.btn_pin_2.config(text="🖊️ Pin区 [2]")

            if hasattr(self, 'lbl_fine_area'):
                if mode in ('pin_grid', 'auto_cavity'):
                    self.lbl_fine_area.config(text="细针最小面积:")
                else:
                    self.lbl_fine_area.config(text="Pin 最小面积:")

    def _set_area_widget(self, kind, val):
        if kind == 'fine':
            v = max(1, int(round(float(val))))
            cur_to = int(float(self.s_area.cget("to")))
            if v > cur_to:
                self.s_area.config(to=max(v, int(cur_to * 1.5)))
            self.s_area.set(v)
            if hasattr(self, 'var_fine_area'):
                self.var_fine_area.set(str(v))
        else:
            if not hasattr(self, 's_coarse_area'):
                return
            v = max(0, int(round(float(val))))
            cur_to = int(float(self.s_coarse_area.cget("to")))
            if v > cur_to:
                self.s_coarse_area.config(to=max(v, int(cur_to * 1.5)))
            self.s_coarse_area.set(v)
            if hasattr(self, 'var_coarse_area'):
                self.var_coarse_area.set(str(v))

    def _on_fine_area_scale(self, v=None):
        if hasattr(self, 'var_fine_area'):
            try:
                self.var_fine_area.set(str(max(1, int(round(float(v if v is not None else self.s_area.get()))))))
            except Exception:
                pass
        self._on_param_slider_changed(v)

    def _on_coarse_area_scale(self, v=None):
        if hasattr(self, 'var_coarse_area'):
            try:
                self.var_coarse_area.set(str(max(0, int(round(float(v if v is not None else self.s_coarse_area.get()))))))
            except Exception:
                pass
        self._on_param_slider_changed(v)

    def _apply_area_entry(self, kind):
        prev_sync = getattr(self, '_syncing_params', False)
        self._syncing_params = True
        try:
            if kind == 'fine':
                raw = self.var_fine_area.get().strip()
                try:
                    val = max(1, int(round(float(raw))))
                except Exception:
                    val = max(1, int(self.s_area.get()))
                self._set_area_widget('fine', val)
            else:
                raw = self.var_coarse_area.get().strip()
                try:
                    val = max(0, int(round(float(raw))))
                except Exception:
                    val = max(0, int(self.s_coarse_area.get()))
                self._set_area_widget('coarse', val)
        finally:
            self._syncing_params = prev_sync
        if not prev_sync:
            self._params_dirty = True
            self.upd_view()

    def _refresh_area_stats_label(self):
        if not hasattr(self, 'lbl_area_stats'):
            return
        parts = []
        for tid in ('1', '2'):
            tmpl = self.engine.templates.get(tid)
            if not isinstance(tmpl, dict):
                continue
            f_areas = []
            grid = tmpl.get('grid') or {}
            for cell in (grid.get('cells') or []):
                a = cell.get('area')
                if a is not None and a > 0:
                    f_areas.append(float(a))
            c_areas = [float(cp['area']) for cp in (tmpl.get('coarse_pins') or []) if cp.get('area', 0) > 0]
            segs = []
            if f_areas:
                segs.append(f"细{int(round(min(f_areas)))}~{int(round(max(f_areas)))}")
            if c_areas:
                segs.append(f"粗{int(round(min(c_areas)))}~{int(round(max(c_areas)))}")
            if segs:
                parts.append(f"T{tid}: " + " | ".join(segs))
        if parts:
            self.lbl_area_stats.config(
                text="实测面积(px²): " + " ; ".join(parts),
                fg=THEME["fg_secondary"],
            )
        else:
            self.lbl_area_stats.config(
                text="💡 调大粗针下限可剔除粗针侧面反光（支持直接输入更大数值）",
                fg=THEME["fg_muted"],
            )

    def _sync_params_to_ui(self, params):
        if not isinstance(params, dict):
            return
        self._syncing_params = True
        try:
            if "edge_thresh" in params or "thresh_min" in params or "s_min" in params:
                self.s_edge_thresh.set(int(round(params.get(
                    "edge_thresh", params.get("thresh_min", params.get("s_min", 80))
                ))))
            if "pin_thresh_min" in params or "thresh_min" in params or "s_min" in params:
                self.s_min.set(int(round(params.get(
                    "pin_thresh_min", params.get("thresh_min", params.get("s_min", 80))
                ))))
            if "pin_thresh_max" in params or "thresh_max" in params or "s_max" in params:
                self.s_max.set(int(round(params.get(
                    "pin_thresh_max", params.get("thresh_max", params.get("s_max", 255))
                ))))
            if "area_min" in params or "s_area" in params:
                self._set_area_widget('fine', params.get("area_min", params.get("s_area", 10)))
            self._set_area_widget('coarse', params.get("coarse_area_min", 0) or 0)
            if "edge_min_len" in params:
                self.s_edge_min_len.set(int(round(params.get("edge_min_len", 20))))
            # 旧版模板/程序未记录 locate_mode 时默认恢复为 edge，避免残留上次状态
            raw_mode = params.get("locate_mode", "edge")
            mode = raw_mode if raw_mode in ('mark_only', 'pin_grid', 'auto_cavity') else 'edge'
            self.var_locate_mode.set(mode)
            if hasattr(self, 'var_grid_angle_refine'):
                self.var_grid_angle_refine.set(bool(params.get("grid_angle_refine", True)))
            if hasattr(self, 'var_channel_mode'):
                raw_ch = str(params.get("channel_mode", "auto")).lower()
                self.var_channel_mode.set(raw_ch if raw_ch in ('auto', 'gray', 'g', 'b', 'r') else 'auto')
            if hasattr(self, 'var_pin_health_check'):
                self.var_pin_health_check.set(bool(params.get("pin_health_check", True)))
            self._refresh_mode_button_labels()
        finally:
            self._syncing_params = False
            self._params_dirty = False

    def _sync_ui_params_to_templates(self):
        if self._params_dirty:
            self.engine.update_template_params(self._get_current_algo_params())
            self._params_dirty = False

    def _on_param_slider_changed(self, v=None):
        if not getattr(self, '_syncing_params', False):
            self._params_dirty = True
        self.upd_view(v)

    def _on_locate_mode_changed(self):
        if not getattr(self, '_syncing_params', False):
            self._params_dirty = True
        self._refresh_mode_button_labels()
        mode = self.var_locate_mode.get()
        if mode == 'mark_only':
            self.lbl_status.config(text="定位模式: 纯Mark定位（跳过壳体找边，制作模板可只画 Pin 框 + Mark）")
        elif mode == 'pin_grid':
            self.lbl_status.config(text="定位模式: 粗针网格（免全局Mark！画「粗针Mark区」+「细针检测区」，检测页直接画宽松待测区）")
        elif mode == 'auto_cavity':
            self.lbl_status.config(text="定位模式: 自动找腔 ★（免Mark/免待测框！支持0画框一键建模，自适应分通道+Top-Hat提针，仅判针）")
        else:
            self.lbl_status.config(text="定位模式: Mark + 找边精定位")
        self.upd_view()

    def save_program(self):
        f = filedialog.asksaveasfilename(defaultextension=".json", title="保存程序", filetypes=[("JSON Files", "*.json")])
        if not f: return
        try:
            self._sync_ui_params_to_templates()
            if self.engine.marks and len(self.engine.templates.get('marks', [])) != len(self.engine.marks):
                self.engine.templates['marks'] = [
                    {'box': list(m['box']), 'img_b64': m['img_b64']}
                    for m in self.engine.marks if 'img_b64' in m
                ]
            cur_p = self._get_current_algo_params()
            prog_data = {
                "templates": self.engine.templates,
                "test_rois": self.test_rois,
                "params": {
                    "edge_thresh": cur_p["edge_thresh"],
                    "pin_thresh_min": cur_p["pin_thresh_min"],
                    "pin_thresh_max": cur_p["pin_thresh_max"],
                    "locate_mode": cur_p["locate_mode"],
                    "grid_angle_refine": cur_p["grid_angle_refine"],
                    "channel_mode": cur_p["channel_mode"],
                    "pin_health_check": cur_p["pin_health_check"],
                    "area_min": cur_p["area_min"],
                    "coarse_area_min": cur_p["coarse_area_min"],
                    "s_min": cur_p["pin_thresh_min"],
                    "s_max": cur_p["pin_thresh_max"],
                    "s_area": cur_p["area_min"],
                    "edge_min_len": cur_p["edge_min_len"],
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
                self._sync_params_to_ui(p)
                self.var_dist_thresh.set(p.get("dist_thresh", 50.0))
                self.var_pixel_size.set(p.get("pixel_size", 5.0))
                self.var_delay.set(p.get("delay", 0.5))
                self.var_mark_exp.set(p.get("mark_exp", 100))

                save_path = p.get("save_path", "")
                self.var_save_path.set(save_path)
                if save_path:
                    self.lbl_save_path.config(fg=THEME["fg_secondary"], text=save_path)
                else:
                    self.lbl_save_path.config(fg="#F87171", text="【未设置保存路径】")

                self.test_rois = [
                    (int(round(r[0])), int(round(r[1])), int(round(r[2])), int(round(r[3])), str(r[4]))
                    for r in prog_data.get("test_rois", [])
                ]
                self._roi_undo_stack.clear()
                self._auto_generated_rois.clear()
                self.selected_box = None

                self.engine.templates = prog_data["templates"]
                self.engine.load_marks_from_templates()
                self.mark_boxes = [m['box'] for m in self.engine.marks]
                self._tmpl_undo_stack.clear()
                self.last_mark_info = None
                self._update_mark_status_label()
                self._refresh_area_stats_label()
                self.redraw_overlays()
                messagebox.showinfo("成功", f"程序加载成功（Mark点: {len(self.engine.marks)}个），请直接输入任务令与工号进行检测！")
                self.lbl_status.config(text=f"程序全部参数与模板已复原 | Mark点: {len(self.engine.marks)}个")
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
        self._cancel_resume_timer()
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
        is_auto_cav = (self.var_locate_mode.get() == 'auto_cavity')
        has_cav_tpl = any(
            isinstance(self.engine.templates.get(tid), dict) and self.engine.templates[tid].get('cavity_pose')
            for tid in ('1', '2')
        )
        if state and not self.engine.marks and not (is_auto_cav and has_cav_tpl):
            if is_auto_cav:
                messagebox.showwarning("警告", "请先在「自动找腔」模式下生成或加载腔体模板！")
            else:
                messagebox.showwarning("警告", "当前模板未包含Mark点！请先在模板制作页面绘制并保存包含Mark点的模板。")
            self.var_auto_trigger.set(False)
            self.auto_trigger_on = False
            return
        self.auto_trigger_on = state
        logger.info(f"自动触发状态切换为: {state}")
        trig_src = "完整腔体自动触发" if (is_auto_cav and has_cav_tpl) else "Mark自动触发"
        self.lbl_status.config(text=f"{trig_src}已{'开启' if state else '关闭'}")

    def on_tab_changed(self, e):
        self.exit_adjust_mode()
        self.draw_mode = None
        self.selected_box = None
        self.showing_result = False
        self.last_mark_info = None
        self._active_rect_res = None
        self._live_edge_preview = []
        self.engine.detect_results = []
        self._hide_ng_crop_strip()
        if self.cv_img is not None:
            if self.sidebar.index("current") == 0 and self.var_preview_type.get() != "none":
                self.upd_view()
            else:
                self.canvas.load_image(self.cv_img)
        self._update_mark_status_label()
        self.lbl_status.config(text="模式切换（左键点击画框可选中，Ctrl+Z 撤销，Delete 删除）")
        self.redraw_overlays()

    def set_mode(self, mode):
        if self.adjust_mode:
            self.exit_adjust_mode()
        self.draw_mode = mode
        if mode is None:
            self.lbl_status.config(text="当前模式: 选中/编辑（左键点选画框，Delete 删除，Ctrl+Z 撤销）")
        else:
            self.selected_box = None
            self.lbl_status.config(text=f"当前绘制: {mode}（轻点已有框可选中，Esc 退出绘制）")
            self.redraw_overlays()

    # ================= 画框撤销 / 选中 / 删除 =================
    _MAX_UNDO_STEPS = 50

    def _is_text_input_focused(self):
        try:
            w = self.focus_get()
            if w is None:
                return False
            return w.winfo_class() in ('Entry', 'TEntry', 'Text', 'Spinbox', 'TSpinbox', 'TCombobox')
        except Exception:
            return False

    def _push_tmpl_undo(self):
        raw_marks = self.engine.templates.get('marks')
        snap = (
            copy.deepcopy(self.tmpl_boxes),
            list(self.mark_boxes),
            copy.deepcopy(raw_marks) if isinstance(raw_marks, list) else [],
        )
        self._tmpl_undo_stack.append(snap)
        if len(self._tmpl_undo_stack) > self._MAX_UNDO_STEPS:
            self._tmpl_undo_stack.pop(0)

    def _push_roi_undo(self):
        snap = (list(self.test_rois), set(self._auto_generated_rois))
        self._roi_undo_stack.append(snap)
        if len(self._roi_undo_stack) > self._MAX_UNDO_STEPS:
            self._roi_undo_stack.pop(0)

    def _on_key_undo(self, e=None):
        if self.is_locked or self._is_text_input_focused():
            return
        self.undo_last_box()
        return "break"

    def _on_key_delete(self, e=None):
        if self.is_locked or self._is_text_input_focused():
            return
        if self.selected_box is not None:
            self.delete_selected_box()
            return "break"

    def _on_key_escape(self, e=None):
        if self.is_locked or self._is_text_input_focused():
            return
        if self.temp_rect_id:
            self.canvas.delete(self.temp_rect_id)
            self.temp_rect_id = None
        if self.draw_mode is not None or self.selected_box is not None:
            self.draw_mode = None
            self.selected_box = None
            self.lbl_status.config(text="已退出绘制模式（左键点击画框可选中）")
            self.redraw_overlays()
            return "break"

    def undo_last_box(self):
        if self.is_locked:
            return
        tab = self.sidebar.index("current")
        if tab == 0:
            if not self._tmpl_undo_stack:
                self.lbl_status.config(text="没有可撤销的模板画框操作")
                return
            boxes, mark_boxes, raw_marks = self._tmpl_undo_stack.pop()
            self.tmpl_boxes = boxes
            self.mark_boxes = mark_boxes
            self.engine.templates['marks'] = raw_marks
            if raw_marks:
                self.engine.load_marks_from_templates()
            elif self.cv_img is not None and mark_boxes:
                self.engine.set_marks(self.cv_img, mark_boxes)
            else:
                self.engine.marks = []
            self.selected_box = None
            self.last_mark_info = None
            self._update_mark_status_label()
            self.upd_view()
            self.redraw_overlays()
            self.lbl_status.config(text=f"已撤销上一步模板画框（剩余可撤销 {len(self._tmpl_undo_stack)} 步）")
        elif tab == 1:
            if not self._roi_undo_stack:
                self.lbl_status.config(text="没有可撤销的检测框操作")
                return
            rois, auto_set = self._roi_undo_stack.pop()
            self.test_rois = rois
            self._auto_generated_rois = auto_set
            self.selected_box = None
            self.engine.detect_results = []
            self.redraw_overlays()
            self.lbl_status.config(text=f"已撤销上一步检测框（剩余可撤销 {len(self._roi_undo_stack)} 步）")

    def _hit_test_box(self, img_x, img_y, tab):
        """命中测试：返回覆盖 (img_x, img_y) 的面积最小的框标识，避免外层大框挡住内层小框。"""
        scale = max(float(getattr(self.canvas, 'scale', 1.0)), 1e-3)
        tol = max(2.0, 4.0 / scale)
        candidates = []

        def _check(box, ident):
            bx, by, bw, bh = box
            if (bx - tol) <= img_x <= (bx + bw + tol) and (by - tol) <= img_y <= (by + bh + tol):
                area = max(1.0, float(bw) * float(bh))
                candidates.append((area, ident))

        if tab == 0:
            for key in ('pin_1', 'pin_2', 'frame_1', 'frame_2'):
                for idx, b in enumerate(self.tmpl_boxes.get(key, [])):
                    _check(b, ('tmpl', key, idx))
            for idx, b in enumerate(self.mark_boxes):
                _check(b, ('mark', idx))
        elif tab == 1:
            for idx, (rx, ry, rw, rh, _tid) in enumerate(self.test_rois):
                _check((rx, ry, rw, rh), ('roi', idx))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def _get_box_label_and_rect(self, ident):
        if not ident:
            return None, None
        kind = ident[0]
        if kind == 'tmpl':
            _, key, idx = ident
            arr = self.tmpl_boxes.get(key, [])
            if 0 <= idx < len(arr):
                lmode = self.var_locate_mode.get()
                if lmode == 'pin_grid':
                    name_map = {
                        'frame_1': 'T1粗针Mark区', 'pin_1': 'T1细针检测区',
                        'frame_2': 'T2粗针Mark区', 'pin_2': 'T2细针检测区',
                    }
                elif lmode == 'auto_cavity':
                    name_map = {
                        'frame_1': 'T1粗针区(可选)', 'pin_1': 'T1 Pin区(可选)',
                        'frame_2': 'T2粗针区(可选)', 'pin_2': 'T2 Pin区(可选)',
                    }
                else:
                    name_map = {
                        'frame_1': 'T1基准框', 'pin_1': 'T1 Pin框',
                        'frame_2': 'T2基准框', 'pin_2': 'T2 Pin框',
                    }
                return f"{name_map.get(key, key)} #{idx+1}", arr[idx]
        elif kind == 'mark':
            _, idx = ident
            if 0 <= idx < len(self.mark_boxes):
                return f"Mark #{idx+1}", self.mark_boxes[idx]
        elif kind == 'roi':
            _, idx = ident
            if 0 <= idx < len(self.test_rois):
                rx, ry, rw, rh, tid = self.test_rois[idx]
                return f"T{tid}检测框 #{idx+1}", (rx, ry, rw, rh)
        return None, None

    def delete_selected_box(self):
        if self.is_locked:
            return
        if not self.selected_box:
            self.lbl_status.config(text="请先左键点击要删除的画框")
            return
        label, rect = self._get_box_label_and_rect(self.selected_box)
        if rect is None:
            self.selected_box = None
            self.redraw_overlays()
            return

        kind = self.selected_box[0]
        if kind == 'tmpl':
            _, key, idx = self.selected_box
            self._push_tmpl_undo()
            self.tmpl_boxes[key].pop(idx)
            self.selected_box = None
            self.upd_view()
            self.redraw_overlays()
            self.lbl_status.config(text=f"已删除 {label}（可 Ctrl+Z 撤销）")
        elif kind == 'mark':
            _, idx = self.selected_box
            self._push_tmpl_undo()
            self.mark_boxes.pop(idx)
            self.engine.remove_mark(idx)
            self.selected_box = None
            self.last_mark_info = None
            self._update_mark_status_label()
            self.redraw_overlays()
            self.lbl_status.config(text=f"已删除 {label}（可 Ctrl+Z 撤销）")
        elif kind == 'roi':
            _, idx = self.selected_box
            self._push_roi_undo()
            removed = self.test_rois.pop(idx)
            self._auto_generated_rois.discard(removed)
            self.selected_box = None
            self.engine.detect_results = []
            self.redraw_overlays()
            self.lbl_status.config(text=f"已删除 {label}（可 Ctrl+Z 撤销）")

    def _collect_template_rois(self, tids=('1', '2')):
        rois = []
        for tid in tids:
            data = self.engine.templates.get(tid)
            if not isinstance(data, dict):
                continue
            boxes = data.get('user_frame_boxes') or []
            if not boxes and data.get('metal_box'):
                boxes = [data['metal_box']]
            for box in boxes:
                x, y, w, h = [int(round(v)) for v in box]
                if w > 0 and h > 0:
                    roi = (x, y, w, h, tid)
                    if roi not in rois:
                        rois.append(roi)
        return rois

    def _auto_sync_test_rois_from_templates(self):
        """生成模板后自动同步检测框：替换旧的自动带出框，保留用户额外手绘的多穴框。"""
        new_auto = self._collect_template_rois(('1', '2'))
        if not new_auto:
            return 0
        kept_manual = [r for r in self.test_rois if r not in self._auto_generated_rois]
        merged = list(new_auto)
        for r in kept_manual:
            if r not in merged:
                merged.append(r)
        if merged != self.test_rois:
            if self.test_rois:
                self._push_roi_undo()
            self.test_rois = merged
            self.engine.detect_results = []
        self._auto_generated_rois = set(new_auto)
        return len(new_auto)

    def delete_last_mark(self):
        if self.mark_boxes:
            self._push_tmpl_undo()
            self.mark_boxes.pop()
            self.engine.pop_mark()
            self.selected_box = None
            self.last_mark_info = None
            self._update_mark_status_label()
            self.redraw_overlays()

    def upd_view(self, v=None):
        if self.cv_img is None:
            return
        if not hasattr(self, 'sidebar'):
            return
        is_tab0 = (self.sidebar.index("current") == 0)
        pv = self.var_preview_type.get() if hasattr(self, 'var_preview_type') else 'none'
        if is_tab0 and pv in ('edge', 'pin', 'tophat'):
            if pv == 'tophat':
                ch_mode = self.var_channel_mode.get() if hasattr(self, 'var_channel_mode') else 'auto'
                pin_gray, _ = self.engine.select_pin_gray(self.cv_img, channel_mode=ch_mode)
                est_r = max(2.5, min(80.0, min(pin_gray.shape[:2]) * 0.02))
                th = self.engine.compute_tophat(pin_gray, pin_radius_px=est_r)
                # 线性拉伸增强视觉可读性，方便一眼看清弱针信噪比
                b = cv2.normalize(th, None, 0, 255, cv2.NORM_MINMAX)
            else:
                gray = cv2.cvtColor(self.cv_img, cv2.COLOR_BGR2GRAY)
                if pv == 'edge':
                    # 与 _find_edges_scanline_subpixel 保持一致：3x3 高斯滤波后按找边阈值二值化
                    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
                    _, b = cv2.threshold(blurred, int(self.s_edge_thresh.get()), 255, cv2.THRESH_BINARY)
                else:
                    # 与 _find_pins_with_centroids 保持一致：按 Pin 上下限区间二值化
                    p_min = int(self.s_min.get())
                    p_max = int(self.s_max.get())
                    if p_min > p_max:
                        p_min, p_max = p_max, p_min
                    b = cv2.inRange(gray, p_min, p_max)
            self.canvas.swap_image(b)
        else:
            self.canvas.swap_image(self.cv_img)

        # 模板页「Mark + 找边」模式下拖动找边阈值/最小连续长度时，实时重算基准边预览框
        is_edge_mode = (self.var_locate_mode.get() == 'edge')
        if is_tab0 and is_edge_mode and not self.adjust_mode and (self.tmpl_boxes['frame_1'] or self.tmpl_boxes['frame_2']):
            e_thresh = int(self.s_edge_thresh.get())
            edge_len = int(self.s_edge_min_len.get())
            live_edges = []
            for tid, col in (('1', '#38BDF8'), ('2', '#FB923C')):
                boxes = self.tmpl_boxes.get(f'frame_{tid}', [])
                if boxes:
                    for eb in self.engine.preview_frame_edges(self.cv_img, boxes, e_thresh, edge_len):
                        live_edges.append((eb, col, tid))
            self._live_edge_preview = live_edges
            self.redraw_overlays()
        elif self._live_edge_preview:
            self._live_edge_preview = []
            self.redraw_overlays()

    def load_img_template(self):
        p = filedialog.askopenfilename()
        if p:
            logger.info(f"加载标准图: {p}")
            img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                logger.error(f"无法解码标准图: {p}")
                messagebox.showerror("错误", f"无法读取图像文件：\n{p}")
                return
            self.cv_img = img
            self.latest_frame = self.cv_img.copy()
            self.raw_detect_img = self.cv_img.copy()
            self.canvas.load_image(self.cv_img)
            self._tmpl_undo_stack.clear()
            self.clear_tmpl_boxes(record_undo=False)

    def clear_tmpl_boxes(self, record_undo=True):
        self.exit_adjust_mode()
        has_any = any(self.tmpl_boxes.values()) or bool(self.mark_boxes)
        if record_undo and has_any:
            self._push_tmpl_undo()
        self.tmpl_boxes = {'frame_1': [], 'pin_1': [], 'frame_2': [], 'pin_2': []}
        self.mark_boxes = []
        self.selected_box = None
        self._live_edge_preview = []
        self.engine.clear_marks()
        self.last_mark_info = None
        self.engine.preview_results = []
        self._update_mark_status_label()
        self.redraw_overlays()

    def analyze_template(self):
        if self.cv_img is None: return
        self.var_preview_type.set("none")
        self._live_edge_preview = []
        self.canvas.swap_image(self.cv_img)
        params = self._get_current_algo_params()
        try:
            msg = self.engine.process_all_templates(
                self.cv_img, self.tmpl_boxes, params, mark_boxes=self.mark_boxes
            )
            self._params_dirty = False
            self.mark_boxes = [m['box'] for m in self.engine.marks]
            self.last_mark_info = None
            self._update_mark_status_label()
            self._refresh_area_stats_label()
            auto_cnt = self._auto_sync_test_rois_from_templates()
            if self.adjust_mode:
                self.exit_adjust_mode()
            self.redraw_overlays()
            extra = f" | 已自动带出 {auto_cnt} 个检测框" if auto_cnt > 0 else ""
            if params.get('locate_mode') == 'mark_only' and not self.engine.marks:
                extra += "（⚠ 纯Mark模式建议至少绘制1个Mark点）"
            self.lbl_status.config(text=f"生成成功: {msg}{extra}")
        except Exception as e:
            logger.error(f"生成双模板预览报错: {e}")
            messagebox.showerror("Error", str(e))

    def save_template(self):
        f = filedialog.asksaveasfilename(defaultextension=".json")
        if f:
            try:
                self._sync_ui_params_to_templates()
                self.engine.save_template(f, self.cv_img, self.mark_boxes)
                self.mark_boxes = [m['box'] for m in self.engine.marks]
                self._update_mark_status_label()
                messagebox.showinfo("OK", f"保存成功（Mark点: {len(self.engine.marks)}个）")
            except Exception as e:
                messagebox.showerror("Err", str(e))

    def load_template_file(self, filepath=None):
        f = filepath or filedialog.askopenfilename(filetypes=[("JSON Files", "*.json")])
        if f:
            ok, msg = self.engine.load_template_file(f)
            extra = ""
            if ok:
                ref_tmpl = self.engine.templates.get('1') or self.engine.templates.get('2')
                if isinstance(ref_tmpl, dict) and isinstance(ref_tmpl.get('params'), dict):
                    self._sync_params_to_ui(ref_tmpl['params'])
                self._refresh_area_stats_label()
                # 当前无检测框时，自动带出模板基准框，省去手动点“模板1/2框”
                if not self.test_rois:
                    auto_cnt = self._auto_sync_test_rois_from_templates()
                    if auto_cnt > 0:
                        extra = f" | 已自动带出 {auto_cnt} 个检测框"
            self.mark_boxes = [m['box'] for m in self.engine.marks]
            self.last_mark_info = None
            self._update_mark_status_label()
            self.lbl_status.config(text=f"{msg}{extra}")
            self.redraw_overlays()

    def load_tmpl_roi(self, tid):
        data = self.engine.templates.get(tid)
        if data:
            new_rois = []
            used_legacy = False
            if 'user_frame_boxes' in data and data['user_frame_boxes']:
                for box in data['user_frame_boxes']:
                    x, y, w, h = [int(round(v)) for v in box]
                    roi = (x, y, w, h, tid)
                    if roi not in self.test_rois and roi not in new_rois:
                        new_rois.append(roi)
            elif 'metal_box' in data:
                used_legacy = True
                x, y, w, h = [int(round(v)) for v in data['metal_box']]
                roi = (x, y, w, h, tid)
                if roi not in self.test_rois:
                    new_rois.append(roi)
            else:
                messagebox.showwarning("警告", f"模板{tid}无检测框数据，请先生成并保存。")
                return

            if new_rois:
                self._push_roi_undo()
                self.test_rois.extend(new_rois)
                self._auto_generated_rois.update(new_rois)
                self.redraw_overlays()
                if used_legacy:
                    self.lbl_status.config(text=f"已成功加载模板 {tid} 的基准检测框 (旧版数据兼容)。")
                else:
                    self.lbl_status.config(text=f"已成功加载模板 {tid} 的用户原始手绘检测框（新增 {len(new_rois)} 个）。")
            else:
                self.lbl_status.config(text=f"模板 {tid} 的检测框已存在，未重复添加。")
        else:
            messagebox.showwarning("警告", f"未找到模板{tid}。")

    def load_test_folder(self):
        d = filedialog.askdirectory()
        if d:
            logger.info(f"加载测试文件夹: {d}")
            exts = ('.jpg', '.jpeg', '.png', '.bmp')
            self.test_img_list = sorted(
                os.path.join(d, x) for x in os.listdir(d)
                if os.path.isfile(os.path.join(d, x)) and x.lower().endswith(exts)
            )
            if self.test_img_list:
                self.curr_idx = 0
                self._load_test_img()
            else:
                messagebox.showinfo("提示", "该文件夹中未找到支持的图像文件 (.jpg/.jpeg/.png/.bmp)。")

    def prev_img(self):
        if self.curr_idx > 0: self.curr_idx -= 1; self._load_test_img()

    def next_img(self):
        if self.curr_idx < len(self.test_img_list)-1: self.curr_idx += 1; self._load_test_img()

    def _load_test_img(self):
        p = self.test_img_list[self.curr_idx]
        logger.info(f"加载测试图像: {p}")
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            logger.error(f"无法解码测试图像: {p}")
            messagebox.showerror("错误", f"无法读取测试图像：\n{p}")
            return
        self.cv_img = img
        self.latest_frame = self.cv_img.copy()
        self.raw_detect_img = self.cv_img.copy()
        self.last_mark_info = None
        self._active_rect_res = None
        self._hide_ng_crop_strip()
        self.canvas.load_image(self.cv_img)
        # 切换测试图片时保留已加载的 test_rois，便于连续批量验证（可用“清除当前检测框”清空）
        self.engine.detect_results = []
        self._update_mark_status_label()
        self.redraw_overlays()
        self.lbl_idx.config(text=f"{self.curr_idx+1}/{len(self.test_img_list)}")

    def clear_test_boxes(self):
        if self.test_rois:
            self._push_roi_undo()
        self.test_rois = []
        self._auto_generated_rois.clear()
        self.selected_box = None
        self._active_rect_res = None
        self._hide_ng_crop_strip()
        self.engine.detect_results = []
        self.last_mark_info = None
        self.showing_result = False
        if self.cv_img is not None:
            self.canvas.load_image(self.cv_img)
        self._update_mark_status_label()
        self.redraw_overlays()

    # ================= 检测主流程 =================
    def run_detection(self):
        if self.is_locked:
            return False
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

        raw_mode_chk = self.var_locate_mode.get()
        if self.cv_img is None:
            return False
        if not self.test_rois:
            if raw_mode_chk == 'auto_cavity':
                has_tpl = any(isinstance(self.engine.templates.get(t), dict) for t in ('1', '2'))
                if not has_tpl:
                    messagebox.showwarning("提示", "请先在「自动找腔」模式下生成或加载模板！")
                    return False
            else:
                return False
        try:
            # 取消上一次 OK 留下的 3 秒自动恢复定时器，防止误解除本次 NG 定格
            self._cancel_resume_timer()

            # 若用户手动拖动过阈值/找边滑块，检测前即时同步到模板参数
            self._sync_ui_params_to_templates()

            # 始终基于未矫正原图执行 Mark 对齐，避免重复点击手动检测时二次平移/旋转失真
            if self.raw_detect_img is None:
                self.raw_detect_img = self.cv_img.copy()
            src_img = self.raw_detect_img.copy()

            raw_mode = self.var_locate_mode.get()
            locate_mode = raw_mode if raw_mode in ('mark_only', 'pin_grid', 'auto_cavity') else 'edge'

            # === Mark点图像刚体校正（粗针网格 / 自动找腔模式自带腔内独立定位，跳过全局Mark强制对齐） ===
            if locate_mode in ('pin_grid', 'auto_cavity'):
                tag_msg = '自动找腔定位(仅判针)' if locate_mode == 'auto_cavity' else '粗针独立定位'
                mark_info = {'status': 'disabled', 'matched': False, 'message': tag_msg}
                self.last_mark_info = mark_info
                self.cv_img = src_img
                self._active_rect_res = None
                self.canvas.swap_image(self.cv_img)
                mark_txt = f" | {tag_msg}"
                mark_matched = None
            else:
                aligned_img, mark_info = self.engine.align_image_by_marks(
                    src_img,
                    self.var_mark_exp.get(),
                    allow_fallback=True,
                )
                self.last_mark_info = mark_info
                self._update_mark_status_label(mark_info)

                if mark_info['matched']:
                    self.cv_img = aligned_img
                    self.canvas.swap_image(self.cv_img)
                    mark_txt = f" | Mark✓({mark_info['message']})"
                elif mark_info['status'] == 'failed':
                    self.cv_img = src_img
                    self.canvas.swap_image(self.cv_img)
                    logger.warning(f"Mark点匹配失败，使用原始图像直接检测: {mark_info['message']}")
                    mark_txt = f" | ⚠ Mark失败({mark_info['message']})"
                else:
                    self.cv_img = src_img
                    mark_txt = ""

                if locate_mode == 'mark_only':
                    mark_matched = (mark_info.get('status') == 'ok')
                    if not self.engine.marks:
                        mark_txt = " | ⚠ 纯Mark模式未配置Mark点"
                else:
                    mark_matched = None
            # ===========================================================

            res = self.engine.detect_batch_process(
                self.cv_img,
                self.test_rois,
                dist_thresh=self.var_dist_thresh.get(),
                pixel_size=self.var_pixel_size.get(),
                offset=(0, 0),
                locate_mode=locate_mode,
                mark_matched=mark_matched,
            )
            self._apply_detect_view_mode()
            self._update_ng_crop_strip(res)

            ok_cnt = sum(1 for r in res if self.engine.is_product_ok(r))
            is_all_ok = (len(res) > 0 and ok_cnt == len(res))

            extra_cav = ""
            if locate_mode == 'auto_cavity' and res and res[0].get('type') == 'product':
                r0 = res[0]
                extra_cav = f" | ch={r0.get('pin_channel', 'gray')} θ={r0.get('angle_deg', 0.0):+.2f}° (壳偏参考:{r0.get('shell_shift_um', 0.0):.1f}um)"
            result_txt = f"检测完成 | 全部OK的产品数: {ok_cnt} / {len(res)}{mark_txt}{extra_cav}"
            logger.info(result_txt)

            save_detection_result(
                self.cv_img,
                self.test_rois,
                self.engine.detect_results,
                is_all_ok,
                path,
                task,
                getattr(self, 'current_sn', ''),
                emp,
                raw_img=src_img,
            )
            self.update_task_stats(is_all_ok)

            # ===== 更新 NG 看板（携带任务令/员工号并加密持久化）及连续NG锁定检查 =====
            sn = (getattr(self, 'current_sn', '') or '').strip()
            if sn:
                if is_all_ok:
                    self.ng_board.mark_ok(sn)
                    self._last_sn_ng_count = 0
                else:
                    reasons = []
                    if mark_info.get('status') == 'failed' or any(r['type'] == 'mark_fail' for r in res):
                        reasons.append("Mark未配置/匹配失败")
                    if any(r['type'] == 'cavity_fail' for r in res):
                        reasons.append("未找到完整腔体")
                    if any(r['type'] == 'coarse_fail' for r in res):
                        reasons.append("粗针定位失败")
                    if any(r['type'] == 'frame_fail' for r in res):
                        reasons.append("未找到基准边")
                    if any(r.get('group_shift_fail') for r in res if r['type'] == 'product'):
                        reasons.append("针组整体偏位")
                    c_lost = sum(1 for r in res if r['type'] == 'product' for p in r.get('coarse_pins', []) if p['actual_box'] is None)
                    c_fail = sum(1 for r in res if r['type'] == 'product' for p in r.get('coarse_pins', []) if p['actual_box'] is not None and p['status'] != 'pass')
                    if c_lost:
                        reasons.append(f"粗针丢失x{c_lost}")
                    if c_fail:
                        reasons.append(f"粗针异常x{c_fail}")
                    lost_pins = [p.get('label', '') for r in res if r['type'] == 'product' for p in r['pins'] if p['actual_box'] is None]
                    fail_pins = [p.get('label', '') for r in res if r['type'] == 'product' for p in r['pins'] if p['actual_box'] is not None and p['status'] == 'fail']
                    weak_pins = [p.get('label', '') for r in res if r['type'] == 'product' for p in r['pins'] if p['status'] == 'weak']
                    def_pins = [p.get('label', '') for r in res if r['type'] == 'product' for p in r['pins'] if p['status'] == 'deform']
                    if lost_pins:
                        tags = [t for t in lost_pins if t][:4]
                        reasons.append(f"Pin丢失x{len(lost_pins)}" + (f"({','.join(tags)})" if tags else ""))
                    if fail_pins:
                        tags = [t for t in fail_pins if t][:4]
                        reasons.append(f"Pin偏位x{len(fail_pins)}" + (f"({','.join(tags)})" if tags else ""))
                    if weak_pins:
                        tags = [t for t in weak_pins if t][:4]
                        reasons.append(f"暗弱疑弯x{len(weak_pins)}" + (f"({','.join(tags)})" if tags else ""))
                    if def_pins:
                        tags = [t for t in def_pins if t][:4]
                        reasons.append(f"面积异常x{len(def_pins)}" + (f"({','.join(tags)})" if tags else ""))
                    ng_reason = " / ".join(reasons) if reasons else "检测NG"

                    ng_count = self.ng_board.mark_ng(sn, reason=ng_reason, task=task, emp=emp)
                    self._last_sn_ng_count = ng_count
                    if ng_count >= self.MAX_NG_LOCK_COUNT:
                        self.lock_interface({
                            "sn": sn,
                            "ng_count": ng_count,
                            "reason": f"同一 SN 连续测试 NG 达到 {ng_count} 次（{ng_reason}）",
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
                    self._resume_after_id = self.after(3000, self.resume_live_ok_callback)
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
        self._resume_after_id = None
        if self.is_locked:
            return
        if getattr(self, 'showing_result', False) and not self.preview_live:
            logger.info("3秒定格结束，自动恢复实时预览 (OK)")
            self.preview_live = True
            self.showing_result = False
            self.raw_detect_img = None
            self.last_mark_info = None
            self._active_rect_res = None
            self._hide_ng_crop_strip()
            self.engine.detect_results = []
            self._update_mark_status_label()
            self.redraw_overlays()
            self.lbl_status.config(text="已恢复实时预览，请将当前OK产品移走...")

    @staticmethod
    def _point_to_seg_dist(px, py, p1, p2):
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        vx, vy = x2 - x1, y2 - y1
        seg2 = vx * vx + vy * vy
        if seg2 < 1e-9:
            return float(np.hypot(px - x1, py - y1))
        t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / seg2))
        return float(np.hypot(px - (x1 + t * vx), py - (y1 + t * vy)))

    # ================= 鼠标事件 =================
    def on_down(self, e):
        if self.adjust_mode:
            img_x, img_y = self.canvas.canvas2img(e.x, e.y)
            scale = max(float(getattr(self.canvas, 'scale', 1.0)), 1e-3)
            tol = max(3.0, 6.0 / scale)

            # 1. 优先命中单个 Pin 交点框
            for item in self.engine.preview_results:
                tmpl_id = item['id']
                res = item['res']
                pins = res['pins']
                for idx, pin in enumerate(pins):
                    x, y, w, h = pin
                    if (x - tol * 0.5) <= img_x <= (x + w + tol * 0.5) and (y - tol * 0.5) <= img_y <= (y + h + tol * 0.5):
                        if res.get('is_pin_grid') and self.engine.templates[tmpl_id].get('grid'):
                            cell = self.engine.templates[tmpl_id]['grid']['cells'][idx]
                            self.drag_info = {
                                'type': 'grid_pin',
                                'tmpl_id': tmpl_id,
                                'pin_idx': idx,
                                'start_img': (img_x, img_y),
                                'orig_du': float(cell.get('du', 0.0)),
                                'orig_dv': float(cell.get('dv', 0.0)),
                            }
                            self.lbl_status.config(text=f"微调单针: {cell.get('label', f'P{idx+1}')}")
                        else:
                            self.drag_info = {
                                'type': 'pin',
                                'tmpl_id': tmpl_id,
                                'pin_idx': idx,
                                'start_img': (img_x, img_y),
                                'orig_box': pin,
                                'orig_vec': self.engine.templates[tmpl_id]['pin_vectors'][idx]['vec']
                            }
                        return

            # 2. 粗针网格模式：命中整行(R) / 整列(C) 线或整片网格区域
            for item in self.engine.preview_results:
                tmpl_id = item['id']
                res = item['res']
                if not res.get('is_pin_grid'):
                    continue
                tmpl = self.engine.templates.get(tmpl_id)
                grid = tmpl.get('grid') if isinstance(tmpl, dict) else None
                if not grid:
                    continue
                best_line = None
                for rl in res.get('row_lines', []):
                    d = self._point_to_seg_dist(img_x, img_y, rl['p1'], rl['p2'])
                    if d <= tol and (best_line is None or d < best_line[0]):
                        best_line = (d, 'grid_row', rl['idx'], rl['label'])
                for cl in res.get('col_lines', []):
                    d = self._point_to_seg_dist(img_x, img_y, cl['p1'], cl['p2'])
                    if d <= tol and (best_line is None or d < best_line[0]):
                        best_line = (d, 'grid_col', cl['idx'], cl['label'])
                if best_line is not None:
                    _, kind, l_idx, l_lbl = best_line
                    orig_val = float(grid['row_coords'][l_idx] if kind == 'grid_row' else grid['col_coords'][l_idx])
                    self.drag_info = {
                        'type': kind,
                        'tmpl_id': tmpl_id,
                        'line_idx': l_idx,
                        'start_img': (img_x, img_y),
                        'orig_val': orig_val,
                    }
                    self.lbl_status.config(text=f"微调整{'行' if kind == 'grid_row' else '列'}: {l_lbl}")
                    return
                gbox = res.get('grid_box')
                if gbox:
                    gx, gy, gw, gh = gbox
                    if gx <= img_x <= gx + gw and gy <= img_y <= gy + gh:
                        self.drag_info = {
                            'type': 'grid_all',
                            'tmpl_id': tmpl_id,
                            'start_img': (img_x, img_y),
                            'orig_rows': list(grid['row_coords']),
                            'orig_cols': list(grid['col_coords']),
                        }
                        self.lbl_status.config(text=f"微调整片标准网格 (T{tmpl_id})")
                        return

            # 3. 传统模式：命中基准虚线框
            for item in self.engine.preview_results:
                tmpl_id = item['id']
                if item['res'].get('is_pin_grid'):
                    continue
                metal_box = item['res'].get('metal_box')
                if metal_box:
                    x, y, w, h = metal_box
                    if x <= img_x <= x + w and y <= img_y <= y + h:
                        self.drag_info = {
                            'type': 'metal',
                            'tmpl_id': tmpl_id,
                            'start_img': (img_x, img_y),
                            'orig_metal': metal_box,
                            'orig_ref_center': self.engine.templates[tmpl_id]['ref_frame_center']
                        }
                        return
            return

        if not self.draw_mode:
            img_x, img_y = self.canvas.canvas2img(e.x, e.y)
            tab = self.sidebar.index("current")
            hit = self._hit_test_box(img_x, img_y, tab)
            self.selected_box = hit
            if hit is not None:
                lbl, _ = self._get_box_label_and_rect(hit)
                self.lbl_status.config(text=f"已选中: {lbl}（按 Delete/Backspace 或点「删选中」删除）")
            else:
                self.lbl_status.config(text="未选中画框")
            self.redraw_overlays()
            return
        self.rect_start = self.canvas.canvas2img(e.x, e.y)
        color = "cyan" if "1" in self.draw_mode else "orange"
        if self.draw_mode == 'mark': color = "purple"
        self.temp_rect_id = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=color, width=2, dash=(2,2), tags="overlay")

    def on_drag(self, e):
        if self.adjust_mode and self.drag_info:
            img_x, img_y = self.canvas.canvas2img(e.x, e.y)
            dx = img_x - self.drag_info['start_img'][0]
            dy = img_y - self.drag_info['start_img'][1]

            if self.drag_info['type'] in ('grid_pin', 'grid_row', 'grid_col', 'grid_all'):
                tmpl_id = self.drag_info['tmpl_id']
                tmpl = self.engine.templates[tmpl_id]
                grid = tmpl['grid']
                theta = float(grid['angle_rad'])
                ca, sa = float(np.cos(theta)), float(np.sin(theta))
                du = ca * dx + sa * dy
                dv = -sa * dx + ca * dy
                dtype = self.drag_info['type']
                if dtype == 'grid_pin':
                    cell = grid['cells'][self.drag_info['pin_idx']]
                    cell['du'] = self.drag_info['orig_du'] + du
                    cell['dv'] = self.drag_info['orig_dv'] + dv
                elif dtype == 'grid_row':
                    grid['row_coords'][self.drag_info['line_idx']] = self.drag_info['orig_val'] + dv
                elif dtype == 'grid_col':
                    grid['col_coords'][self.drag_info['line_idx']] = self.drag_info['orig_val'] + du
                elif dtype == 'grid_all':
                    grid['row_coords'] = [v + dv for v in self.drag_info['orig_rows']]
                    grid['col_coords'] = [u + du for u in self.drag_info['orig_cols']]
                pv = next((it['res'] for it in self.engine.preview_results if it['id'] == tmpl_id), None)
                self.engine.rebuild_grid_template(tmpl, preview_res=pv)
                self.redraw_overlays()
                return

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
                self.engine.templates[tmpl_id]['metal_box'] = (new_x, new_y, new_w, new_h)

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
        tab = self.sidebar.index("current")
        if w < 5 or h < 5:
            # 处于绘制模式时，轻点 (<5px) 也能直接选中已有框，方便随时 Delete 删除
            hit = self._hit_test_box(end[0], end[1], tab)
            if hit is not None or self.selected_box is not None:
                self.selected_box = hit
                if hit is not None:
                    lbl, _ = self._get_box_label_and_rect(hit)
                    self.lbl_status.config(text=f"已选中: {lbl}（按 Delete 删除，继续拖拽可画新框）")
                self.redraw_overlays()
            return

        self.selected_box = None
        if tab == 0:
            if self.draw_mode in self.tmpl_boxes:
                self._push_tmpl_undo()
                self.tmpl_boxes[self.draw_mode].append((x, y, w, h))
                if self.draw_mode in ('frame_1', 'frame_2'):
                    self.upd_view()
            elif self.draw_mode == 'mark':
                if len(self.mark_boxes) >= 3:
                    messagebox.showwarning("提示", "最多只能绘制3个Mark点！")
                else:
                    self._push_tmpl_undo()
                    added = self.engine.add_mark(self.cv_img, (x, y, w, h)) if self.cv_img is not None else (x, y, w, h)
                    self.mark_boxes.append(added if added is not None else (x, y, w, h))
                    self.last_mark_info = None
                    self._update_mark_status_label()
        elif tab == 1:
            if self.draw_mode == 'test_roi_1':
                self._push_roi_undo()
                self.test_rois.append((x, y, w, h, '1'))
            elif self.draw_mode == 'test_roi_2':
                self._push_roi_undo()
                self.test_rois.append((x, y, w, h, '2'))

        self.redraw_overlays()

    # ================= 旋正腔体放大视图 & NG 针局部特写 =================
    def _toggle_rect_view(self):
        self.var_rect_view.set(not bool(self.var_rect_view.get()))
        self._apply_detect_view_mode()

    def _apply_detect_view_mode(self):
        if self.cv_img is None:
            return
        if self.sidebar.index("current") != 1:
            self._active_rect_res = None
            return
        want_rect = bool(self.var_rect_view.get()) if hasattr(self, 'var_rect_view') else False
        rect_cand = None
        if want_rect:
            for r in self.engine.detect_results:
                if r.get('type') == 'product' and r.get('rect_img') is not None:
                    rect_cand = r
                    break
        if rect_cand is not None:
            self._active_rect_res = rect_cand
            self.canvas.load_image(rect_cand['rect_img'])
        else:
            was_rect = self._active_rect_res is not None
            self._active_rect_res = None
            if was_rect:
                self.canvas.load_image(self.cv_img)
            else:
                self.canvas.swap_image(self.cv_img)
        self.redraw_overlays()

    def _focus_canvas_on_box(self, box, pad_px=24):
        if not box or self.canvas.org_image_pil is None:
            return
        bx, by, bw, bh = box
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        vw = max(12.0, bw + 2.0 * pad_px)
        vh = max(12.0, bh + 2.0 * pad_px)
        scale = min(cw / vw, ch / vh) * 0.82
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        self.canvas.scale = max(0.2, min(scale, 32.0))
        self.canvas.offset_x = cw * 0.5 - cx * self.canvas.scale
        self.canvas.offset_y = ch * 0.5 - cy * self.canvas.scale
        self.canvas.redraw()
        self.redraw_overlays()

    def _hide_ng_crop_strip(self):
        strip = getattr(self, 'ng_crop_strip', None)
        if strip is not None:
            strip.pack_forget()
        self._ng_crop_refs = []

    def _update_ng_crop_strip(self, results):
        strip = getattr(self, 'ng_crop_strip', None)
        cards_wrap = getattr(self, 'ng_crop_cards_frame', None)
        if strip is None or cards_wrap is None:
            return
        for w in cards_wrap.winfo_children():
            w.destroy()
        self._ng_crop_refs = []

        # 收集全部 NG 针（含粗针与细针），按严重程度排序
        sev_map = {'lost': 0, 'fail': 1, 'weak': 2, 'deform': 3}
        ng_items = []
        for r in (results or []):
            if r.get('type') != 'product':
                continue
            use_rect = (r.get('rect_img') is not None)
            src = r['rect_img'] if use_rect else self.cv_img
            for p in list(r.get('coarse_pins', [])) + list(r.get('pins', [])):
                st = p.get('status', 'pass')
                if st != 'pass':
                    ng_items.append((sev_map.get(st, 9), -float(p.get('dist', 0.0)), r, p, src, use_rect))

        if not ng_items:
            strip.pack_forget()
            return

        ng_items.sort(key=lambda x: (x[0], x[1]))
        total_ng = len(ng_items)
        show_items = ng_items[:8]
        self.lbl_ng_strip_title.config(
            text=f"⚠ NG 针局部放大特写 ({total_ng} 颗异常" + (f"，显示前 {len(show_items)} 颗" if total_ng > len(show_items) else "") + " | 绿十字=理论 红箭头=实测 | 点击定位)"
        )

        ff = THEME["font_family"]
        for _, _, r_item, p_info, src, use_rect in show_items:
            crop_bgr = self.engine.build_ng_pin_crop(src, p_info, use_rect_coords=use_rect, out_size=74)
            if crop_bgr is None:
                continue
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(crop_rgb))
            self._ng_crop_refs.append(photo)

            st = p_info.get('status', 'fail')
            border_c = "#F59E0B" if st in ('weak', 'deform') else "#EF4444"
            card = tk.Frame(cards_wrap, bg="#26171C", highlightthickness=1, highlightbackground=border_c, cursor="hand2")
            card.pack(side="left", padx=4, pady=2)

            img_lbl = tk.Label(card, image=photo, bg="#0F1115", bd=0, cursor="hand2")
            img_lbl.pack(padx=3, pady=(3, 2))

            plbl = p_info.get('label', 'Pin')
            reason = p_info.get('reason') or ('缺针' if st == 'lost' else ('暗弱' if st == 'weak' else ('面积' if st == 'deform' else '偏位')))
            if st == 'lost':
                sub_txt = "Lost"
            elif st == 'weak':
                sub_txt = f"SNR:{p_info.get('snr', 0):.1f}"
            elif st == 'deform':
                sub_txt = f"面积:{p_info.get('area_ratio', 0)*100:.0f}%"
            else:
                sub_txt = f"{p_info.get('dist', 0):.1f}um"

            t1 = tk.Label(card, text=f"{plbl} [{reason}]", bg="#26171C", fg="#FCA5A5" if st in ('lost', 'fail') else "#FCD34D", font=(ff, 8, "bold"), cursor="hand2")
            t1.pack(padx=3)
            t2 = tk.Label(card, text=sub_txt, bg="#26171C", fg=THEME["fg_secondary"], font=(THEME["font_mono"], 8), cursor="hand2")
            t2.pack(padx=3, pady=(0, 3))

            def _on_click_card(_ev=None, res_ref=r_item, pin_ref=p_info):
                if self._active_rect_res is res_ref and res_ref.get('rect_overlay'):
                    ro = res_ref['rect_overlay']
                    match_p = next(
                        (x for x in ro['pins'] + ro['coarse_pins'] if x.get('label') == pin_ref.get('label')),
                        None
                    )
                    target_box = (match_p.get('actual_box') or match_p.get('pred_box')) if match_p else None
                else:
                    target_box = pin_ref.get('actual_box') or pin_ref.get('pred_box')
                if target_box:
                    self._focus_canvas_on_box(target_box, pad_px=22)

            for w_bind in (card, img_lbl, t1, t2):
                w_bind.bind("<Button-1>", _on_click_card)

        strip.pack(side="bottom", fill="x")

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

            for eb, col, tid in getattr(self, '_live_edge_preview', []):
                self._rect(eb, col, 2, dash=(3, 3))
                self._text(eb[0], eb[1] - 4, f"T{tid}边预览", col)

            for item in self.engine.preview_results:
                is_t1 = (item['id'] == '1')
                col_frame = "magenta" if is_t1 else "cyan"
                col_pin = "lime" if is_t1 else "gold"
                res = item['res']
                if res.get('is_pin_grid'):
                    line_col = "#38BDF8" if is_t1 else "#FBBF24"
                    cquad = res.get('cavity_quad')
                    if cquad and len(cquad) == 4:
                        q_pts = []
                        for qp in cquad:
                            cx_q, cy_q = self.canvas.img2canvas(qp[0], qp[1])
                            q_pts.extend([cx_q, cy_q])
                        self.canvas.create_polygon(q_pts, outline="#22D3EE", fill="", width=2, dash=(5, 3), tags="overlay")
                    for rl in res.get('row_lines', []):
                        p1 = self.canvas.img2canvas(*rl['p1'])
                        p2 = self.canvas.img2canvas(*rl['p2'])
                        self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill=line_col, dash=(3, 3), width=1, tags="overlay")
                        if self.adjust_mode:
                            self.canvas.create_oval(p1[0]-3, p1[1]-3, p1[0]+3, p1[1]+3, fill=line_col, outline="#FFFFFF", tags="overlay")
                            self.canvas.create_text(p1[0]-5, p1[1], text=rl['label'], fill=line_col, anchor="e", font=("Arial", 8, "bold"), tags="overlay")
                    for cl in res.get('col_lines', []):
                        p1 = self.canvas.img2canvas(*cl['p1'])
                        p2 = self.canvas.img2canvas(*cl['p2'])
                        self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill=line_col, dash=(3, 3), width=1, tags="overlay")
                        if self.adjust_mode:
                            self.canvas.create_oval(p1[0]-3, p1[1]-3, p1[0]+3, p1[1]+3, fill=line_col, outline="#FFFFFF", tags="overlay")
                            self.canvas.create_text(p1[0], p1[1]-5, text=cl['label'], fill=line_col, anchor="s", font=("Arial", 8, "bold"), tags="overlay")
                    for ax1, ax2 in res.get('coarse_axes', []):
                        c1 = self.canvas.img2canvas(*ax1)
                        c2 = self.canvas.img2canvas(*ax2)
                        self.canvas.create_line(c1[0], c1[1], c2[0], c2[1], fill="#EF4444", width=2, tags="overlay")
                    for idx_c, cb in enumerate(res.get('coarse_pins', []), start=1):
                        self._rect(cb, "#38BDF8", 2)
                        self._text(cb[0], cb[1] - 2, f"M{idx_c}", "#38BDF8")
                    for p in res['pins']:
                        self._rect(p, col_pin, 2 if self.adjust_mode else 1)
                else:
                    for p in res['pins']: self._rect(p, col_pin, 2)
                    for l in res['dashed_lines']:
                        p1 = self.canvas.img2canvas(l[0], l[1]); p2 = self.canvas.img2canvas(l[2], l[3])
                        self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill=col_frame, dash=(4,4), tags="overlay")
                    metal_box = res.get('metal_box')
                    if metal_box:
                        self._rect(metal_box, "yellow", 2, dash=(4,4))

        elif tab == 1:
            # 若当前处于「旋正放大腔体」视图，直接绘制旋正坐标系下的网格与针脚
            if self._active_rect_res is not None and self._active_rect_res.get('rect_overlay'):
                r_res = self._active_rect_res
                ro = r_res['rect_overlay']
                cbox = ro.get('cavity_box')
                if cbox:
                    self._rect(cbox, "#22D3EE", 2, dash=(5, 3))
                    hdr = (
                        f"[旋正腔体视图] θ={r_res.get('angle_deg', 0.0):+.2f}° | ch={r_res.get('pin_channel', 'gray')} "
                        f"| 壳偏参考={r_res.get('shell_shift_um', 0.0):.1f}um(仅参考)"
                    )
                    self._text(cbox[0], max(12, cbox[1] - 4), hdr, "#22D3EE")
                for rl in ro.get('row_lines', []):
                    p1 = self.canvas.img2canvas(*rl['p1'])
                    p2 = self.canvas.img2canvas(*rl['p2'])
                    self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#0EA5E9", dash=(2, 3), width=1, tags="overlay")
                for cl in ro.get('col_lines', []):
                    p1 = self.canvas.img2canvas(*cl['p1'])
                    p2 = self.canvas.img2canvas(*cl['p2'])
                    self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#0EA5E9", dash=(2, 3), width=1, tags="overlay")
                for ax1, ax2 in ro.get('coarse_axes', []):
                    c1 = self.canvas.img2canvas(*ax1)
                    c2 = self.canvas.img2canvas(*ax2)
                    self.canvas.create_line(c1[0], c1[1], c2[0], c2[1], fill="#EF4444", width=2, tags="overlay")
                for cp in ro.get('coarse_pins', []):
                    st_c = cp.get('status', 'pass')
                    cc = "#38BDF8" if st_c == 'pass' else ("#F59E0B" if st_c in ('weak', 'deform') else "red")
                    self._rect(cp['pred_box'], "yellow", 1, dash=(2, 2))
                    if cp['actual_box']:
                        self._rect(cp['actual_box'], cc, 2)
                        if st_c != 'pass':
                            c_tag = cp.get('reason') or f"{cp['dist']:.1f}um"
                            if st_c == 'fail':
                                c_tag = f"{cp['dist']:.1f}um"
                            self._text(cp['actual_box'][0], cp['actual_box'][1] - 6, f"{cp.get('label','M')} {c_tag}", cc)
                    else:
                        self._text(cp['pred_box'][0], cp['pred_box'][1] - 4, f"{cp.get('label','M')} 缺针", "red")
                dense = len(ro.get('pins', [])) > 16
                for p in ro.get('pins', []):
                    st = p.get('status', 'pass')
                    c = "lime" if st == 'pass' else ("#F59E0B" if st in ('weak', 'deform') else "red")
                    self._rect(p['pred_box'], "yellow", 1, dash=(2, 2))
                    plbl = p.get('label', '')
                    if p['actual_box']:
                        self._rect(p['actual_box'], c, 2 if st != 'pass' else (1 if dense else 2))
                        if st != 'pass' or not dense:
                            if st == 'weak':
                                txt = f"{plbl} 暗弱(SNR:{p.get('snr',0):.1f})".strip()
                            elif st == 'deform':
                                txt = f"{plbl} 面积({p.get('area_ratio',0)*100:.0f}%)".strip()
                            else:
                                txt = f"{plbl} {p['dist']:.1f}um".strip()
                            self._text(p['actual_box'][0], p['actual_box'][1] - 8, txt, c)
                    else:
                        self._text(p['pred_box'][0], p['pred_box'][1] - 4, f"{plbl} 缺针".strip(), "red")
                return

            if self.engine.marks:
                m_status = self.last_mark_info.get('status') if self.last_mark_info else None
                m_color = "#34D399" if m_status == 'ok' else ("#F87171" if m_status == 'failed' else "#A78BFA")
                m_suffix = "✓" if m_status == 'ok' else ("✗" if m_status == 'failed' else "")
                for idx, m in enumerate(self.engine.marks, start=1):
                    mb = m['box']
                    self._rect(mb, m_color, 1, dash=(3, 3))
                    self._text(mb[0], mb[1] - 4, f"M{idx}{m_suffix}", m_color)

            for (x,y,w,h,tid) in self.test_rois:
                color = "cyan" if tid=='1' else "magenta"
                self._rect((x,y,w,h), color, 1, dash=(4,4))
                self._text(x, y, f"T{tid}", color)

            for res in self.engine.detect_results:
                if res['type'] in ('error', 'frame_fail', 'mark_fail', 'coarse_fail', 'cavity_fail'):
                    self._rect(res['box'], "red", 2)
                    lbl_txt = "Mark Fail" if res['type'] == 'mark_fail' else res.get('msg', 'Fail')
                    self._text(res['box'][0], max(14, res['box'][1]), lbl_txt, "red")
                elif res['type'] == 'product':
                    lmode = res.get('locate_mode', 'edge')
                    if lmode in ('pin_grid', 'auto_cavity'):
                        if lmode == 'auto_cavity' and res.get('cavity_quad') and len(res['cavity_quad']) == 4:
                            q_pts = []
                            for qp in res['cavity_quad']:
                                cx_q, cy_q = self.canvas.img2canvas(qp[0], qp[1])
                                q_pts.extend([cx_q, cy_q])
                            self.canvas.create_polygon(q_pts, outline="#22D3EE", fill="", width=2, tags="overlay")
                        for rl in res.get('row_lines', []):
                            p1 = self.canvas.img2canvas(*rl['p1'])
                            p2 = self.canvas.img2canvas(*rl['p2'])
                            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#0EA5E9", dash=(2, 3), width=1, tags="overlay")
                        for cl in res.get('col_lines', []):
                            p1 = self.canvas.img2canvas(*cl['p1'])
                            p2 = self.canvas.img2canvas(*cl['p2'])
                            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#0EA5E9", dash=(2, 3), width=1, tags="overlay")
                        for ax1, ax2 in res.get('coarse_axes', []):
                            c1 = self.canvas.img2canvas(*ax1)
                            c2 = self.canvas.img2canvas(*ax2)
                            self.canvas.create_line(c1[0], c1[1], c2[0], c2[1], fill="#EF4444", width=2, tags="overlay")
                        for cp in res.get('coarse_pins', []):
                            st_c = cp.get('status', 'pass')
                            cc = "#38BDF8" if st_c == 'pass' else ("#F59E0B" if st_c in ('weak', 'deform') else "red")
                            self._rect(cp['pred_box'], "yellow", 1, dash=(2, 2))
                            if cp['actual_box']:
                                self._rect(cp['actual_box'], cc, 2)
                                if st_c != 'pass':
                                    self._text(cp['actual_box'][0], cp['actual_box'][1] - 6, f"{cp.get('label','M')} {cp['dist']:.1f}um", cc)
                            else:
                                self._text(cp['pred_box'][0], cp['pred_box'][1] - 4, f"{cp.get('label','M')} Lost", "red")
                        fb = res['frame_box']
                        if lmode == 'auto_cavity':
                            hdr_col = "#22D3EE"
                            hdr = f"自动找腔 θ={res.get('angle_deg', 0.0):+.2f}° ch={res.get('pin_channel', 'gray')}"
                        else:
                            hdr_col = "red" if res.get('group_shift_fail') else "#38BDF8"
                            hdr = f"粗针网格 θ={res.get('angle_deg', 0.0):+.2f}°"
                            if res.get('group_shift_fail'):
                                hdr += f" ⚠整组偏位{res.get('group_shift_um', 0.0):.1f}um"
                        self._text(fb[0], max(14, fb[1] - 4), hdr, hdr_col)
                    elif lmode == 'mark_only':
                        self._rect(res['frame_box'], "#A78BFA", 1, dash=(3, 3))
                        fb = res['frame_box']
                        self._text(fb[0], fb[1] - 4, "纯Mark", "#A78BFA")
                    else:
                        frame_col = "#F59E0B" if res.get('border_touched') else "blue"
                        self._rect(res['frame_box'], frame_col, 2 if res.get('border_touched') else 1)
                        if res.get('border_touched'):
                            fb = res['frame_box']
                            self._text(fb[0], fb[1] - 4, "⚠贴边", "#F59E0B")
                    dense = len(res.get('pins', [])) > 16
                    for p in res['pins']:
                        st = p.get('status', 'pass')
                        c = "lime" if st == 'pass' else ("#F59E0B" if st in ('weak', 'deform') else "red")
                        self._rect(p['pred_box'], "yellow", 1, dash=(2, 2))
                        plbl = p.get('label', '')
                        if p['actual_box']:
                            self._rect(p['actual_box'], c, 2 if st != 'pass' else (1 if dense else 2))
                            if st != 'pass' or not dense:
                                if st == 'weak':
                                    txt = f"{plbl} 暗弱(SNR:{p.get('snr',0):.1f})".strip()
                                elif st == 'deform':
                                    txt = f"{plbl} 面积({p.get('area_ratio',0)*100:.0f}%)".strip()
                                else:
                                    txt = f"{plbl} {p['dist']:.1f}um".strip()
                                self._text(p['actual_box'][0], p['actual_box'][1] - 10, txt, c)
                        else:
                            txt = f"{plbl} Lost".strip()
                            self._text(p['pred_box'][0], p['pred_box'][1], txt, "red")

        # 选中框高亮（含四角手柄与标签）
        if self.selected_box is not None and tab in (0, 1):
            sel_kind = self.selected_box[0]
            if (tab == 0 and sel_kind in ('tmpl', 'mark')) or (tab == 1 and sel_kind == 'roi'):
                sel_lbl, sel_rect = self._get_box_label_and_rect(self.selected_box)
                if sel_rect is not None:
                    sx, sy, sw, sh = sel_rect
                    self._rect(sel_rect, "#F43F5E", 3)
                    c1 = self.canvas.img2canvas(sx, sy)
                    c2 = self.canvas.img2canvas(sx + sw, sy + sh)
                    hs = 4
                    for hx, hy in ((c1[0], c1[1]), (c2[0], c1[1]), (c1[0], c2[1]), (c2[0], c2[1])):
                        self.canvas.create_rectangle(
                            hx - hs, hy - hs, hx + hs, hy + hs,
                            fill="#F43F5E", outline="#FFFFFF", width=1, tags="overlay"
                        )
                    self._text(sx, sy - 4, f"[已选] {sel_lbl}", "#F43F5E")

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
        self.is_live = False
        self._cancel_camera_loop()
        self._cancel_resume_timer()
        if hasattr(self, 'cap') and self.cap: self.cap.release()
        self.destroy()


if __name__ == "__main__":
    app = ModernUI()
    app.mainloop()