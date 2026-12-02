import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2

class ScrollableFrame(ttk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        self.canvas = tk.Canvas(self, bg="#2E2E2E", highlightthickness=0)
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
    """SN扫码输入对话框封装"""
    def __init__(self, parent, on_entered_cb):
        self.parent = parent
        self.on_entered_cb = on_entered_cb
        self.window = None
        self.x = None
        self.y = None
        self.sn_entry = None
        
    def show(self):
        if self.window and self.window.winfo_exists():
            self.window.focus_set()
            return

        self.window = tk.Toplevel(self.parent)
        self.window.title("SN扫码输入")
        
        # 记忆恢复上次弹窗的位置
        if self.x is not None and self.y is not None:
            x_str = f"+{self.x}" if self.x >= 0 else str(self.x)
            y_str = f"+{self.y}" if self.y >= 0 else str(self.y)
            self.window.geometry(f"400x130{x_str}{y_str}")
        else:
            self.window.geometry("400x130")
            
        self.window.attributes("-topmost", True)
        self.window.transient(self.parent) 
        
        def on_close():
            if self.window:
                self.x = self.window.winfo_x()
                self.y = self.window.winfo_y()
                self.window.destroy()
                self.window = None

        self.window.protocol("WM_DELETE_WINDOW", on_close)

        ttk.Label(self.window, text="请使用扫码枪扫描SN (自动回车触发):", font=("Segoe UI", 11)).pack(pady=10)
        self.sn_entry = ttk.Entry(self.window, font=("Segoe UI", 14))
        self.sn_entry.pack(fill="x", padx=20, pady=5)
        self.sn_entry.focus_set()
        
        def on_entered(event):
            sn = self.sn_entry.get().strip()
            on_close()
            self.on_entered_cb(sn)

        self.sn_entry.bind('<Return>', on_entered)