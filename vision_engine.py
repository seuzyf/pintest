import cv2
import numpy as np
import json
import base64
import logging

logger = logging.getLogger("VisionEngine")


class VisionEngine:
    def __init__(self):
        self.templates = {'1': None, '2': None}
        self.marks = []
        self.preview_results = []
        self.detect_results = []

    def load_template_file(self, filepath):
        try:
            logger.info(f"正在加载模板文件: {filepath}")
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if "pin_vectors" in data:
                self.templates['1'] = data
                self.templates['2'] = None
            else:
                self.templates = data

            self.load_marks_from_templates()

            c1 = len(self.templates.get('1', {}).get('pin_vectors', [])) if self.templates.get('1') else 0
            c2 = len(self.templates.get('2', {}).get('pin_vectors', [])) if self.templates.get('2') else 0
            m_cnt = len(self.marks)
            logger.info(f"模板加载成功 | T1: {c1} Pins, T2: {c2} Pins, Marks: {m_cnt}")
            return True, f"模板加载成功 | T1: {c1} Pins, T2: {c2} Pins | Mark点: {m_cnt}个"
        except Exception as e:
            logger.error(f"模板加载失败: {str(e)}")
            return False, f"模板加载失败: {str(e)}"

    def _build_mark_entry(self, img, box):
        """从图像中裁切 Mark 模板，分别返回运行时条目（含 img_cv2）与可 JSON 序列化条目"""
        h_img, w_img = img.shape[:2]
        x, y, w, h = [int(round(v)) for v in box]
        x_c = max(0, min(x, w_img - 1))
        y_c = max(0, min(y, h_img - 1))
        w_c = max(1, min(w, w_img - x_c))
        h_c = max(1, min(h, h_img - y_c))

        roi = img[y_c:y_c + h_c, x_c:x_c + w_c].copy()
        b64 = self._encode_img(roi)
        runtime_entry = {
            'box': (x_c, y_c, w_c, h_c),
            'img_cv2': roi,
            'img_b64': b64,
        }
        serializable_entry = {
            'box': [x_c, y_c, w_c, h_c],
            'img_b64': b64,
        }
        return runtime_entry, serializable_entry

    def set_marks(self, img, mark_boxes):
        """同步更新内存中的 Mark（含 img_cv2）以及可序列化的 templates['marks']"""
        self.marks = []
        serialized = []
        if img is not None and mark_boxes:
            for box in mark_boxes:
                rt_item, ser_item = self._build_mark_entry(img, box)
                self.marks.append(rt_item)
                serialized.append(ser_item)
        self.templates['marks'] = serialized
        return [m['box'] for m in self.marks]

    def add_mark(self, img, box):
        """新增单个 Mark 并立即同步到 templates['marks']"""
        if img is None:
            return None
        rt_item, ser_item = self._build_mark_entry(img, box)
        self.marks.append(rt_item)
        self.templates.setdefault('marks', []).append(ser_item)
        return rt_item['box']

    def pop_mark(self):
        """移除最后一个 Mark"""
        if self.marks:
            self.marks.pop()
        if isinstance(self.templates.get('marks'), list) and self.templates['marks']:
            self.templates['marks'].pop()

    def remove_mark(self, idx):
        """按索引移除指定 Mark"""
        if 0 <= idx < len(self.marks):
            self.marks.pop(idx)
        raw = self.templates.get('marks')
        if isinstance(raw, list) and 0 <= idx < len(raw):
            raw.pop(idx)

    def clear_marks(self):
        """清空所有 Mark"""
        self.marks = []
        self.templates['marks'] = []

    def load_marks_from_templates(self):
        """从 self.templates['marks'] 解码 Mark 模板到 self.marks"""
        self.marks = []
        raw_marks = self.templates.get('marks', [])
        if not isinstance(raw_marks, list):
            return self.marks
        for idx, m in enumerate(raw_marks):
            if not isinstance(m, dict) or 'box' not in m or 'img_b64' not in m:
                logger.warning(f"Mark#{idx + 1} 数据不完整，已跳过")
                continue
            try:
                box = tuple(int(round(v)) for v in m['box'])
                if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                    logger.warning(f"Mark#{idx + 1} 框尺寸非法: {m['box']}，已跳过")
                    continue
                img_cv = self._decode_img(m['img_b64'])
                if img_cv is None or img_cv.size == 0:
                    logger.warning(f"Mark#{idx + 1} 图像解码失败，已跳过")
                    continue
                self.marks.append({
                    'box': box,
                    'img_cv2': img_cv,
                    'img_b64': m['img_b64'],
                })
            except Exception as e:
                logger.warning(f"Mark#{idx + 1} 加载异常: {e}")
        return self.marks

    def save_template(self, filepath, img, mark_boxes):
        if not self.templates.get('1') and not self.templates.get('2'):
            logger.warning("尝试保存模板时没有任何数据")
            raise ValueError("没有任何模板数据")

        norm_boxes = [tuple(int(round(v)) for v in b) for b in (mark_boxes or [])]
        existing_boxes = [tuple(int(round(v)) for v in m['box']) for m in self.marks]
        if not norm_boxes:
            self.clear_marks()
        elif img is not None and norm_boxes != existing_boxes:
            self.set_marks(img, norm_boxes)
        elif 'marks' not in self.templates or len(self.templates['marks']) != len(self.marks):
            self.templates['marks'] = [
                {'box': list(m['box']), 'img_b64': m['img_b64']}
                for m in self.marks if 'img_b64' in m
            ]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.templates, f, ensure_ascii=False)
        logger.info(f"模板已保存至: {filepath} (Mark点: {len(self.marks)}个)")

    def _encode_img(self, img):
        _, buf = cv2.imencode('.png', img)
        return base64.b64encode(buf).decode('utf-8')

    def _decode_img(self, b64_str):
        buf = base64.b64decode(b64_str)
        arr = np.frombuffer(buf, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def calculate_center_distance(self, boxA, boxB):
        """计算两个边界框中心点之间的欧氏距离"""
        cA_x = boxA[0] + boxA[2] / 2.0
        cA_y = boxA[1] + boxA[3] / 2.0
        cB_x = boxB[0] + boxB[2] / 2.0
        cB_y = boxB[1] + boxB[3] / 2.0
        return float(np.sqrt((cA_x - cB_x) ** 2 + (cA_y - cB_y) ** 2))

    @staticmethod
    def _clip_box(box, w_img, h_img):
        x, y, w, h = [int(round(v)) for v in box]
        x1 = max(0, min(x, w_img))
        y1 = max(0, min(y, h_img))
        x2 = max(x1, min(x + w, w_img))
        y2 = max(y1, min(y + h, h_img))
        return x1, y1, x2 - x1, y2 - y1

    def update_template_params(self, params):
        """将界面调整后的阈值/找边参数同步到所有已加载模板"""
        if not isinstance(params, dict):
            return
        for tid in ('1', '2'):
            tmpl = self.templates.get(tid)
            if isinstance(tmpl, dict):
                cur = dict(tmpl.get('params') or {})
                cur.update(params)
                tmpl['params'] = cur

    def preview_frame_edges(self, img, frame_boxes, thresh_val, edge_min_len=20):
        """轻量找边预览（用于拖动滑块时实时显示基准边效果）"""
        if img is None or not frame_boxes:
            return []
        h_img, w_img = img.shape[:2]
        out = []
        for box in frame_boxes:
            fx, fy, fw, fh = self._clip_box(box, w_img, h_img)
            if fw < 10 or fh < 10:
                continue
            roi = img[fy:fy + fh, fx:fx + fw]
            eb = self._find_edges_scanline(roi, thresh_val, edge_min_len)
            if eb:
                out.append((fx + eb[0], fy + eb[1], eb[2], eb[3]))
        return out

    @staticmethod
    def get_edge_thresh(params):
        """读取找边阈值（兼容旧模板仅保存 thresh_min / s_min）"""
        return float(params.get('edge_thresh', params.get('thresh_min', params.get('s_min', 80))))

    @staticmethod
    def get_pin_thresh(params):
        """读取 Pin 阈值上下限（兼容旧模板 thresh_min/thresh_max 或 s_min/s_max）"""
        p_min = float(params.get('pin_thresh_min', params.get('thresh_min', params.get('s_min', 80))))
        p_max = float(params.get('pin_thresh_max', params.get('thresh_max', params.get('s_max', 255))))
        return (p_min, p_max) if p_min <= p_max else (p_max, p_min)

    @staticmethod
    def get_locate_mode(params):
        mode = (params or {}).get('locate_mode', 'edge')
        if mode in ('mark_only', 'pin_grid', 'auto_cavity'):
            return mode
        return 'edge'

    def process_all_templates(self, img, all_boxes, params, mark_boxes=None):
        self.preview_results = []
        prev_marks = self.templates.get('marks')
        self.templates = {'1': None, '2': None}
        info = []
        mode = self.get_locate_mode(params)
        logger.info(f"开始生成模板特征... (定位模式={mode})")

        if mode == 'auto_cavity':
            # 自动找腔支持 0 画框一键建模（默认生成 T1）；若用户画了框则按用户区域限定
            t1_ready = True
            t2_ready = bool(all_boxes.get('pin_2')) or bool(all_boxes.get('frame_2'))
        else:
            t1_ready = bool(all_boxes['pin_1']) and (mode == 'mark_only' or bool(all_boxes['frame_1']))
            t2_ready = bool(all_boxes['pin_2']) and (mode == 'mark_only' or bool(all_boxes['frame_2']))

        if t1_ready:
            res1 = self._generate_single_template(img, all_boxes.get('frame_1', []), all_boxes.get('pin_1', []), params)
            self.templates['1'] = res1['data']
            self.preview_results.append({'id': '1', 'res': res1['preview']})
            if mode in ('pin_grid', 'auto_cavity'):
                g = res1['data']['grid']
                nc = len(res1['data']['coarse_pins'])
                nf = len(res1['data']['pin_vectors'])
                ch_tag = f" ch={res1['data'].get('pin_channel', 'gray')}" if mode == 'auto_cavity' else ""
                if nc > 0:
                    info.append(f"T1: {nc}粗针 / {len(g['row_coords'])}×{len(g['col_coords'])}网格({nf}细针){ch_tag}")
                else:
                    info.append(f"T1: {len(g['row_coords'])}×{len(g['col_coords'])}网格({nf}针){ch_tag}")
            else:
                info.append(f"T1: {len(res1['data']['pin_vectors'])} Pins")

        if t2_ready:
            res2 = self._generate_single_template(img, all_boxes.get('frame_2', []), all_boxes.get('pin_2', []), params)
            self.templates['2'] = res2['data']
            self.preview_results.append({'id': '2', 'res': res2['preview']})
            if mode in ('pin_grid', 'auto_cavity'):
                g = res2['data']['grid']
                nc = len(res2['data']['coarse_pins'])
                nf = len(res2['data']['pin_vectors'])
                ch_tag = f" ch={res2['data'].get('pin_channel', 'gray')}" if mode == 'auto_cavity' else ""
                if nc > 0:
                    info.append(f"T2: {nc}粗针 / {len(g['row_coords'])}×{len(g['col_coords'])}网格({nf}细针){ch_tag}")
                else:
                    info.append(f"T2: {len(g['row_coords'])}×{len(g['col_coords'])}网格({nf}针){ch_tag}")
            else:
                info.append(f"T2: {len(res2['data']['pin_vectors'])} Pins")

        if mark_boxes is not None:
            self.set_marks(img, mark_boxes)
        elif prev_marks is not None:
            self.templates['marks'] = prev_marks
            if not self.marks and prev_marks:
                self.load_marks_from_templates()

        if self.marks and mode not in ('pin_grid', 'auto_cavity'):
            info.append(f"Mark: {len(self.marks)}个")
        if mode == 'mark_only':
            info.append("纯Mark模式")
        elif mode == 'pin_grid':
            info.append("粗针网格模式(免全局Mark)")
        elif mode == 'auto_cavity':
            info.append("自动找腔模式(免Mark/免待测框/仅判针)")

        if info:
            return " | ".join(info)
        if mode == 'mark_only':
            return "请至少绘制 Pin 区框"
        if mode == 'pin_grid':
            return "请同时绘制「粗针Mark区」与「细针检测区」"
        return "未画完整的框"

    # ================= 粗针定位 + 标准行列网格 =================
    @staticmethod
    def _estimate_grid_angle(pts):
        """从点阵近邻向量鲁棒估计网格水平主轴角度（弧度，范围 [-pi/4, pi/4]）。"""
        n = len(pts)
        if n < 2:
            return 0.0
        arr = np.asarray(pts, dtype=np.float64)
        h_pairs = []
        v_pairs = []
        for i in range(n):
            diffs = arr - arr[i]
            dx = diffs[:, 0]
            dy = diffs[:, 1]
            dist = np.hypot(dx, dy)
            # 水平向右近邻（±45°内）
            h_mask = (dx > 1.0) & (np.abs(dy) <= dx)
            if np.any(h_mask):
                idx = int(np.where(h_mask)[0][np.argmin(dist[h_mask])])
                h_pairs.append((float(dist[idx]), float(np.arctan2(dy[idx], dx[idx]))))
            # 竖直向下近邻（±45°内）
            v_mask = (dy > 1.0) & (np.abs(dx) <= dy)
            if np.any(v_mask):
                idx = int(np.where(v_mask)[0][np.argmin(dist[v_mask])])
                v_pairs.append((float(dist[idx]), float(np.arctan2(dy[idx], dx[idx]) - np.pi / 2.0)))

        if len(h_pairs) >= 2:
            dists = np.array([p[0] for p in h_pairs])
            med_d = float(np.median(dists))
            keep = [p[1] for p in h_pairs if p[0] <= 1.45 * med_d]
            if keep:
                return float(np.median(keep))
        if len(v_pairs) >= 2:
            dists = np.array([p[0] for p in v_pairs])
            med_d = float(np.median(dists))
            keep = [p[1] for p in v_pairs if p[0] <= 1.45 * med_d]
            if keep:
                ang = float(np.median(keep))
                while ang > np.pi / 4.0:
                    ang -= np.pi / 2.0
                while ang < -np.pi / 4.0:
                    ang += np.pi / 2.0
                return ang
        return 0.0

    @staticmethod
    def _estimate_axis_pitch(uv_pts, axis):
        """估计点阵在 u(axis=0) 或 v(axis=1) 方向的基本节距（抗弯针与分段大间距）。"""
        n = len(uv_pts)
        if n < 2:
            return 10.0
        arr = np.asarray(uv_pts, dtype=np.float64)
        other = 1 - axis
        steps = []
        for i in range(n):
            d_main = arr[:, axis] - arr[i, axis]
            d_oth = np.abs(arr[:, other] - arr[i, other])
            mask = (d_main > 1.5) & (d_oth <= d_main * 0.75)
            if np.any(mask):
                cand = d_main[mask]
                steps.append(float(np.min(cand)))
        if steps:
            return max(3.0, float(np.median(steps)))
        vals = np.sort(arr[:, axis])
        diffs = np.diff(vals)
        big = diffs[diffs > 2.0]
        return float(np.median(big)) if len(big) > 0 else 10.0

    @staticmethod
    def _cluster_1d(vals, tol):
        """将 1D 坐标按间距阈值聚类，返回 (centers_list, assignment_per_val)。"""
        n = len(vals)
        if n == 0:
            return [], []
        order = np.argsort(vals)
        groups = [[int(order[0])]]
        for idx in order[1:]:
            idx = int(idx)
            if vals[idx] - vals[groups[-1][-1]] <= tol:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        centers = [float(np.median([vals[i] for i in g])) for g in groups]
        assign = [0] * n
        for g_idx, g in enumerate(groups):
            for i in g:
                assign[i] = g_idx
        return centers, assign

    def _fit_pin_grid(self, fine_items, coarse_items, ref_center):
        """
        将细针聚类并鲁棒拟合为正交行列标准网格（支持任意不等距与空针位）。
        单颗/少数弯针（如 R3-C5）因中位数拟合不会带偏行/列线。
        """
        rx, ry = float(ref_center[0]), float(ref_center[1])
        fine_xy = np.array([[it['cx'], it['cy']] for it in fine_items], dtype=np.float64)
        all_xy = fine_xy
        if len(coarse_items) >= 2 and len(fine_items) < 6:
            c_xy = np.array([[it['cx'], it['cy']] for it in coarse_items], dtype=np.float64)
            all_xy = np.vstack([fine_xy, c_xy])

        theta = self._estimate_grid_angle(all_xy)
        row_coords, col_coords = [], []
        row_ids, col_ids = [], []

        for pass_idx in range(2):
            ca, sa = float(np.cos(theta)), float(np.sin(theta))
            dx = fine_xy[:, 0] - rx
            dy = fine_xy[:, 1] - ry
            u = ca * dx + sa * dy
            v = -sa * dx + ca * dy
            uv = np.column_stack([u, v])

            pitch_u = self._estimate_axis_pitch(uv, 0)
            pitch_v = self._estimate_axis_pitch(uv, 1)
            tol_u = max(2.5, 0.44 * pitch_u)
            tol_v = max(2.5, 0.44 * pitch_v)

            col_coords, col_ids = self._cluster_1d(u, tol_u)
            row_coords, row_ids = self._cluster_1d(v, tol_v)

            if pass_idx == 0 and len(fine_items) >= 4 and (len(col_coords) >= 2 or len(row_coords) >= 2):
                # 用内点精修网格倾角 theta
                grid_uv = np.array([[col_coords[c], row_coords[r]] for r, c in zip(row_ids, col_ids)], dtype=np.float64)
                errs = np.linalg.norm(uv - grid_uv, axis=1)
                med_e = float(np.median(errs))
                mad = float(np.median(np.abs(errs - med_e)))
                inlier_thr = max(1.5, med_e + 2.8 * max(mad, 0.25))
                mask = errs <= inlier_thr
                if int(np.sum(mask)) >= 3:
                    p_g = grid_uv[mask]
                    p_g = p_g - p_g.mean(axis=0)
                    p_w = fine_xy[mask]
                    p_w = p_w - p_w.mean(axis=0)
                    a = float(np.sum(p_g[:, 0] * p_w[:, 0] + p_g[:, 1] * p_w[:, 1]))
                    b = float(np.sum(p_g[:, 0] * p_w[:, 1] - p_g[:, 1] * p_w[:, 0]))
                    if np.hypot(a, b) > 1e-6:
                        new_theta = float(np.arctan2(b, a))
                        if abs(new_theta - theta) < np.radians(15.0):
                            theta = new_theta

        # 若极端情况出现两颗针落入同一 (r, c)，保留更接近交点的，另一颗保留真实偏移 (du, dv)
        ca, sa = float(np.cos(theta)), float(np.sin(theta))
        used_rc = {}
        cells = []
        order = sorted(range(len(fine_items)), key=lambda i: (row_ids[i], col_ids[i], fine_items[i]['cx']))
        for i in order:
            r = int(row_ids[i])
            c = int(col_ids[i])
            it = fine_items[i]
            bx, by, bw, bh = it['box']
            key = (r, c)
            du, dv = 0.0, 0.0
            if key in used_rc:
                ddx = it['cx'] - rx
                ddy = it['cy'] - ry
                du = float((ca * ddx + sa * ddy) - col_coords[c])
                dv = float((-sa * ddx + ca * ddy) - row_coords[r])
                used_rc[key] += 1
                lbl = f"R{r + 1}-C{c + 1}_{used_rc[key]}"
            else:
                used_rc[key] = 1
                lbl = f"R{r + 1}-C{c + 1}"
            cells.append({
                'r': r,
                'c': c,
                'label': lbl,
                'size': [int(max(1, bw)), int(max(1, bh))],
                'du': du,
                'dv': dv,
            })

        return {
            'angle_rad': float(theta),
            'row_coords': [float(x) for x in row_coords],
            'col_coords': [float(x) for x in col_coords],
            'cells': cells,
        }

    @staticmethod
    def _build_grid_geometry(grid, ref_center, coarse_pins=None, R=None, t=None):
        """
        根据模板 grid 计算世界坐标下的行线、列线、交点向量与参考 L 轴。
        若提供 (R, t)，则额外应用从模板坐标到检测图像的刚体变换 x' = R @ x + t。
        """
        rx, ry = float(ref_center[0]), float(ref_center[1])
        theta = float(grid['angle_rad'])
        ca, sa = float(np.cos(theta)), float(np.sin(theta))
        rows = [float(v) for v in grid.get('row_coords', [])]
        cols = [float(u) for u in grid.get('col_coords', [])]

        def _uv_to_world(u, v):
            wx = rx + ca * u - sa * v
            wy = ry + sa * u + ca * v
            if R is not None and t is not None:
                nx = float(R[0, 0] * wx + R[0, 1] * wy + t[0])
                ny = float(R[1, 0] * wx + R[1, 1] * wy + t[1])
                return (nx, ny)
            return (float(wx), float(wy))

        u_min = min(cols) if cols else 0.0
        u_max = max(cols) if cols else 0.0
        v_min = min(rows) if rows else 0.0
        v_max = max(rows) if rows else 0.0
        pad_u = max(8.0, 0.06 * (u_max - u_min))
        pad_v = max(8.0, 0.08 * (v_max - v_min))

        row_lines = []
        for r_idx, v_val in enumerate(rows):
            row_lines.append({
                'idx': r_idx,
                'label': f"R{r_idx + 1}",
                'p1': _uv_to_world(u_min - pad_u, v_val),
                'p2': _uv_to_world(u_max + pad_u, v_val),
            })

        col_lines = []
        for c_idx, u_val in enumerate(cols):
            col_lines.append({
                'idx': c_idx,
                'label': f"C{c_idx + 1}",
                'p1': _uv_to_world(u_val, v_min - pad_v),
                'p2': _uv_to_world(u_val, v_max + pad_v),
            })

        # 生成细针与粗针各自的参考 L 形基准轴（直观对应工程坐标系）
        axes = []
        if rows and cols:
            axes.append((_uv_to_world(u_min - pad_u * 0.5, v_max), _uv_to_world(u_max + pad_u * 0.5, v_max)))
            axes.append((_uv_to_world(u_max, v_min - pad_v * 0.5), _uv_to_world(u_max, v_max + pad_v * 0.5)))
        if coarse_pins:
            c_uv = []
            for cp in coarse_pins:
                vx, vy = float(cp['vec'][0]), float(cp['vec'][1])
                c_uv.append((ca * vx + sa * vy, -sa * vx + ca * vy))
            cu_min = min(p[0] for p in c_uv)
            cu_max = max(p[0] for p in c_uv)
            cv_min = min(p[1] for p in c_uv)
            cv_max = max(p[1] for p in c_uv)
            cpad_u = max(6.0, 0.15 * max(cu_max - cu_min, 10.0))
            cpad_v = max(6.0, 0.08 * max(cv_max - cv_min, 10.0))
            axes.append((_uv_to_world(cu_min - cpad_u, cv_max), _uv_to_world(cu_max + cpad_u * 0.5, cv_max)))
            axes.append((_uv_to_world(cu_max, cv_min - cpad_v), _uv_to_world(cu_max, cv_max + cpad_v * 0.5)))

        return row_lines, col_lines, axes, _uv_to_world

    def rebuild_grid_template(self, tmpl_data, preview_res=None):
        """
        根据 tmpl_data['grid'] 重新生成 pin_vectors（及可选预览字典），
        供微调模式拖拽行线/列线/单针/整网以及一键等距化后同步使用。
        """
        grid = tmpl_data.get('grid')
        if not grid:
            return
        ref_center = tmpl_data['ref_frame_center']
        rx, ry = float(ref_center[0]), float(ref_center[1])
        coarse_pins = tmpl_data.get('coarse_pins', [])
        row_lines, col_lines, axes, uv_to_world = self._build_grid_geometry(grid, ref_center, coarse_pins)

        rows = grid['row_coords']
        cols = grid['col_coords']
        vectors = []
        preview_pins = []
        pin_labels = []
        for cell in grid['cells']:
            r = int(cell['r'])
            c = int(cell['c'])
            u = float(cols[c]) + float(cell.get('du', 0.0))
            v = float(rows[r]) + float(cell.get('dv', 0.0))
            wx, wy = uv_to_world(u, v)
            pw, ph = int(max(1, cell['size'][0])), int(max(1, cell['size'][1]))
            lbl = cell.get('label', f"R{r + 1}-C{c + 1}")
            vectors.append({
                'vec': (float(wx - rx), float(wy - ry)),
                'size': (pw, ph),
                'label': lbl,
                'r': r,
                'c': c,
            })
            preview_pins.append((
                int(round(wx - pw / 2.0)),
                int(round(wy - ph / 2.0)),
                pw,
                ph,
            ))
            pin_labels.append(lbl)

        tmpl_data['pin_vectors'] = vectors

        coarse_boxes = []
        for cp in coarse_pins:
            vx, vy = float(cp['vec'][0]), float(cp['vec'][1])
            cw, ch = int(max(1, cp['size'][0])), int(max(1, cp['size'][1]))
            coarse_boxes.append((
                int(round(rx + vx - cw / 2.0)),
                int(round(ry + vy - ch / 2.0)),
                cw,
                ch,
            ))

        if preview_res is not None:
            preview_res['pins'] = preview_pins
            preview_res['pin_labels'] = pin_labels
            preview_res['row_lines'] = row_lines
            preview_res['col_lines'] = col_lines
            preview_res['coarse_axes'] = axes
            preview_res['coarse_pins'] = coarse_boxes
            preview_res['is_pin_grid'] = True
            if preview_pins:
                gx1 = min(b[0] for b in preview_pins) - 6
                gy1 = min(b[1] for b in preview_pins) - 6
                gx2 = max(b[0] + b[2] for b in preview_pins) + 6
                gy2 = max(b[1] + b[3] for b in preview_pins) + 6
                preview_res['grid_box'] = (gx1, gy1, max(1, gx2 - gx1), max(1, gy2 - gy1))

    def equalize_template_grid(self, tmpl_id):
        """将指定粗针网格模板的行距、列距按最小二乘直线一键规则化为等距理想网格，并清零单针微调偏移。"""
        tmpl_data = self.templates.get(tmpl_id)
        if not isinstance(tmpl_data, dict) or not tmpl_data.get('grid'):
            return False, f"模板 {tmpl_id} 不是粗针网格模板"
        grid = tmpl_data['grid']
        for key in ('row_coords', 'col_coords'):
            arr = np.asarray(grid.get(key, []), dtype=np.float64)
            n = len(arr)
            if n >= 3:
                idx = np.arange(n, dtype=np.float64)
                slope, intercept = np.polyfit(idx, arr, 1)
                grid[key] = [float(intercept + slope * i) for i in range(n)]
        for cell in grid.get('cells', []):
            cell['du'] = 0.0
            cell['dv'] = 0.0
        pv = None
        for item in self.preview_results:
            if item['id'] == tmpl_id:
                pv = item['res']
                break
        self.rebuild_grid_template(tmpl_data, preview_res=pv)
        return True, f"模板 {tmpl_id} 网格已一键等距化 ({len(grid['row_coords'])}行 × {len(grid['col_coords'])}列)"

    @staticmethod
    def _fit_rigid_2d(src_pts, dst_pts):
        """求解 2D 刚体变换 dst ≈ R @ src + t（无缩放、无镜像），返回 (R_2x2, t_2, angle_deg, residuals)。"""
        src = np.asarray(src_pts, dtype=np.float64)
        dst = np.asarray(dst_pts, dtype=np.float64)
        if len(src) == 1:
            t = dst[0] - src[0]
            R = np.eye(2, dtype=np.float64)
            return R, t, 0.0, np.array([0.0], dtype=np.float64)
        cs = src.mean(axis=0)
        cd = dst.mean(axis=0)
        s0 = src - cs
        d0 = dst - cd
        a = float(np.sum(s0[:, 0] * d0[:, 0] + s0[:, 1] * d0[:, 1]))
        b = float(np.sum(s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0]))
        norm = float(np.hypot(a, b))
        if norm < 1e-9:
            c, s = 1.0, 0.0
        else:
            c, s = a / norm, b / norm
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        t = cd - R @ cs
        pred = (src @ R.T) + t
        res = np.linalg.norm(pred - dst, axis=1)
        ang_deg = float(np.degrees(np.arctan2(s, c)))
        return R, t, ang_deg, res

    def _match_coarse_constellation(self, tpl_pts, cand_pts, max_angle_deg=25.0, match_tol_px=8.0, coarse_trim_tol_px=3.0):
        """
        在候选点中寻找与模板粗针点群刚体一致的最佳子集（抗缺针、抗弯针、抗反光杂点）。
        返回 dict: {'R', 't', 'angle_deg', 'matches': [(tpl_idx, cand_idx)], 'inlier_count'} 或 None。
        """
        m = len(tpl_pts)
        k = len(cand_pts)
        if m == 0 or k == 0:
            return None
        tpl = np.asarray(tpl_pts, dtype=np.float64)
        cnd = np.asarray(cand_pts, dtype=np.float64)

        if m == 1:
            dists = np.linalg.norm(cnd - tpl[0], axis=1)
            best_j = int(np.argmin(dists))
            R = np.eye(2, dtype=np.float64)
            t = cnd[best_j] - tpl[0]
            return {'R': R, 't': t, 'angle_deg': 0.0, 'matches': [(0, best_j)], 'inlier_count': 1}

        if k < 2:
            return None

        # 选取跨度最大且尽量覆盖不同针的模板基准点对（最多 14 对，即使缺 2~3 颗粗针仍有完好点对）
        pair_list = []
        for a in range(m):
            for b in range(a + 1, m):
                lab = float(np.hypot(tpl[b, 0] - tpl[a, 0], tpl[b, 1] - tpl[a, 1]))
                if lab >= 4.0:
                    pair_list.append((lab, a, b))
        if not pair_list:
            return None
        pair_list.sort(reverse=True)
        anchors = pair_list[:min(14, len(pair_list))]

        max_ang_rad = float(np.radians(max_angle_deg))
        # 预计算候选点两两向量与距离
        c_dx = cnd[None, :, 0] - cnd[:, None, 0]
        c_dy = cnd[None, :, 1] - cnd[:, None, 1]
        c_len = np.hypot(c_dx, c_dy)
        c_ang = np.arctan2(c_dy, c_dx)

        best_key = None
        best_matches = None
        best_pose = None

        for lab, a, b in anchors:
            t_ang = float(np.arctan2(tpl[b, 1] - tpl[a, 1], tpl[b, 0] - tpl[a, 0]))
            len_tol = max(3.0, min(match_tol_px * 1.5, 0.14 * lab))
            d_ang = (c_ang - t_ang + np.pi) % (2.0 * np.pi) - np.pi
            valid = (np.abs(c_len - lab) <= len_tol) & (np.abs(d_ang) <= max_ang_rad)
            ii, jj = np.where(valid)
            for idx_p in range(len(ii)):
                i = int(ii[idx_p])
                j = int(jj[idx_p])
                if i == j:
                    continue
                ang = float(d_ang[i, j])
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
                t_mid_t = 0.5 * (tpl[a] + tpl[b])
                t_mid_c = 0.5 * (cnd[i] + cnd[j])
                t = t_mid_c - R @ t_mid_t

                proj = (tpl @ R.T) + t
                # 1对1贪心最近邻匹配
                dmat = np.hypot(proj[:, None, 0] - cnd[None, :, 0], proj[:, None, 1] - cnd[None, :, 1])
                ti, cj = np.where(dmat <= match_tol_px)
                if len(ti) < 2:
                    continue
                order = np.argsort(dmat[ti, cj])
                used_t = set()
                used_c = set()
                matches = []
                sse = 0.0
                for o in order:
                    tt = int(ti[o])
                    cc = int(cj[o])
                    if tt in used_t or cc in used_c:
                        continue
                    used_t.add(tt)
                    used_c.add(cc)
                    matches.append((tt, cc))
                    dd = float(dmat[tt, cc])
                    sse += dd * dd
                cnt = len(matches)
                # 优先最多内点数，其次最小均方误差，其次更小旋转角
                key = (cnt, -sse / max(cnt, 1), -abs(ang))
                if best_key is None or key > best_key:
                    best_key = key
                    best_matches = matches
                    best_pose = (R, t)

        if best_matches is None:
            return None

        # 用匹配对做刚体 Kabsch 精拟合；若粗针 >= 4 颗且存在单颗弯针，自动剔除离群粗针后再拟合
        inliers = list(best_matches)
        R, t, ang_deg, res = self._fit_rigid_2d(
            [tpl[a] for a, _ in inliers],
            [cnd[b] for _, b in inliers],
        )
        max_trim = max(1, m // 4) if m >= 4 else 0
        for _ in range(max_trim):
            if len(inliers) <= 3:
                break
            worst = int(np.argmax(res))
            if float(res[worst]) <= coarse_trim_tol_px:
                break
            inliers.pop(worst)
            R, t, ang_deg, res = self._fit_rigid_2d(
                [tpl[a] for a, _ in inliers],
                [cnd[b] for _, b in inliers],
            )

        if abs(ang_deg) > max_angle_deg:
            return None

        # 基于精拟合位姿重新做一次全量 1-to-1 粗针关联（把被剔除的弯针也标回对应索引以便报偏位）
        proj = (tpl @ R.T) + t
        dmat = np.hypot(proj[:, None, 0] - cnd[None, :, 0], proj[:, None, 1] - cnd[None, :, 1])
        ti, cj = np.where(dmat <= max(match_tol_px * 1.35, 10.0))
        order = np.argsort(dmat[ti, cj])
        used_t, used_c = set(), set()
        final_matches = []
        for o in order:
            tt, cc = int(ti[o]), int(cj[o])
            if tt in used_t or cc in used_c:
                continue
            used_t.add(tt)
            used_c.add(cc)
            final_matches.append((tt, cc))

        return {
            'R': R,
            't': t,
            'angle_deg': ang_deg,
            'matches': final_matches,
            'inliers': inliers,
            'inlier_count': len(inliers),
        }

    def _generate_pin_grid_template(self, img, clipped_frames, pin_boxes, tmpl_params, pin_min, pin_max):
        """生成「粗针Mark + 细针标准网格」模板。"""
        h_img, w_img = img.shape[:2]
        area_min = max(1.0, float(tmpl_params.get('area_min', 10)))
        user_coarse_min = max(0.0, float(tmpl_params.get('coarse_area_min', 0) or 0))
        coarse_area_min = user_coarse_min if user_coarse_min > 0.0 else area_min
        tmpl_params['area_min'] = int(round(area_min))
        tmpl_params['coarse_area_min'] = int(round(user_coarse_min))
        tmpl_params['grid_angle_refine'] = bool(tmpl_params.get('grid_angle_refine', True))

        if not clipped_frames:
            raise ValueError("粗针网格模式下请先绘制「粗针Mark区」")

        # 1. 提取粗针 Mark 候选（使用独立的粗针最小面积，过滤粗针侧面反光碎点并去重）
        raw_coarse = []
        for fx, fy, fw, fh in clipped_frames:
            cands = self._find_pins_with_centroids(img[fy:fy + fh, fx:fx + fw], pin_min, pin_max, coarse_area_min)
            for it in cands:
                bx, by, bw, bh = it['box']
                cx, cy = fx + it['cx'], fy + it['cy']
                if any(np.hypot(cx - o['cx'], cy - o['cy']) < 3.0 for o in raw_coarse):
                    continue
                raw_coarse.append({
                    'box': (fx + bx, fy + by, bw, bh),
                    'cx': cx,
                    'cy': cy,
                    'area': max(1.0, float(it['area'])),
                })

        if not raw_coarse:
            raise ValueError(
                f"「粗针Mark区」内未提取到粗针（请检查 Pin 阈值 {int(round(pin_min))}~{int(round(pin_max))} "
                f"与 粗针最小面积={int(round(coarse_area_min))}，可切换「Pin」预览确认）"
            )

        # 若粗针框不小心扫到大片金属外框反光（面积 > 5×中位面积），自动过滤
        if len(raw_coarse) >= 3:
            med_a = float(np.median([c['area'] for c in raw_coarse]))
            filtered = [c for c in raw_coarse if c['area'] <= max(med_a * 4.5, 25.0)]
            if filtered:
                raw_coarse = filtered

        # 按行列顺序给粗针编号 M1..Mk
        raw_coarse.sort(key=lambda c: (c['cy'], c['cx']))
        c_areas = [c['area'] for c in raw_coarse]
        ref_center = (
            float(np.mean([c['cx'] for c in raw_coarse])),
            float(np.mean([c['cy'] for c in raw_coarse])),
        )
        coarse_pins = []
        for idx, c in enumerate(raw_coarse, start=1):
            coarse_pins.append({
                'label': f"M{idx}",
                'vec': (float(c['cx'] - ref_center[0]), float(c['cy'] - ref_center[1])),
                'size': [int(max(1, c['box'][2])), int(max(1, c['box'][3]))],
                'area': float(c['area']),
            })

        # 2. 提取细针检测区候选（去重，且跳过与粗针重叠的点）
        clipped_pins = []
        fine_items = []
        for box in (pin_boxes or []):
            px, py, pw, ph = self._clip_box(box, w_img, h_img)
            if pw < 1 or ph < 1:
                continue
            clipped_pins.append((px, py, pw, ph))
            cands = self._find_pins_with_centroids(img[py:py + ph, px:px + pw], pin_min, pin_max, area_min)
            for it in cands:
                bx, by, bw, bh = it['box']
                cx, cy = px + it['cx'], py + it['cy']
                if any(np.hypot(cx - o['cx'], cy - o['cy']) < 3.0 for o in raw_coarse):
                    continue
                if any(np.hypot(cx - o['cx'], cy - o['cy']) < 3.0 for o in fine_items):
                    continue
                fine_items.append({
                    'box': (px + bx, py + by, bw, bh),
                    'cx': cx,
                    'cy': cy,
                    'area': max(1.0, float(it['area'])),
                })

        if not fine_items:
            raise ValueError(
                f"「细针检测区」内未提取到细针（请检查 Pin 阈值 {int(round(pin_min))}~{int(round(pin_max))} "
                f"与 最小面积={int(round(area_min))}）"
            )

        # 3. 鲁棒拟合细针正交行列标准网格
        grid = self._fit_pin_grid(fine_items, raw_coarse, ref_center)

        # 4. 自动生成宽松整只连接器 ROI（并集外扩，便于检测页直接带出）
        all_boxes = clipped_frames + clipped_pins
        ux1 = min(b[0] for b in all_boxes)
        uy1 = min(b[1] for b in all_boxes)
        ux2 = max(b[0] + b[2] for b in all_boxes)
        uy2 = max(b[1] + b[3] for b in all_boxes)
        pad = max(14, int(round(0.08 * max(ux2 - ux1, uy2 - uy1))))
        rx1 = max(0, ux1 - pad)
        ry1 = max(0, uy1 - pad)
        rx2 = min(w_img, ux2 + pad)
        ry2 = min(h_img, uy2 + pad)
        union_roi = (int(rx1), int(ry1), max(1, int(rx2 - rx1)), max(1, int(ry2 - ry1)))

        cx1 = min(c['box'][0] for c in raw_coarse) - 4
        cy1 = min(c['box'][1] for c in raw_coarse) - 4
        cx2 = max(c['box'][0] + c['box'][2] for c in raw_coarse) + 4
        cy2 = max(c['box'][1] + c['box'][3] for c in raw_coarse) + 4
        metal_box = (int(cx1), int(cy1), max(1, int(cx2 - cx1)), max(1, int(cy2 - cy1)))

        f_areas = [f['area'] for f in fine_items]
        tmpl_data = {
            'ref_frame_center': ref_center,
            'pin_vectors': [],
            'params': tmpl_params,
            'metal_box': metal_box,
            'user_frame_boxes': [union_roi],
            'coarse_region_boxes': clipped_frames,
            'fine_region_boxes': clipped_pins,
            'coarse_pins': coarse_pins,
            'coarse_area_stats': {
                'min': float(min(c_areas)),
                'med': float(np.median(c_areas)),
                'max': float(max(c_areas)),
                'fine_max': float(max(f_areas)),
                'fine_med': float(np.median(f_areas)),
            },
            'grid': grid,
        }
        preview = {
            'dashed_lines': [],
            'ref_center': ref_center,
            'pins': [],
            'metal_box': metal_box,
        }
        self.rebuild_grid_template(tmpl_data, preview_res=preview)
        return {'data': tmpl_data, 'preview': preview}

    # ================= 自适应分通道 + Top-Hat + 自动找腔 (auto_cavity) =================
    @staticmethod
    def _is_color_neutral(img, diff_tol=3.0):
        """判断三通道图像是否接近中性灰度（单色/白光无偏色）。"""
        if img is None or len(img.shape) < 3 or img.shape[2] < 3:
            return True
        # 下采样快速估计，避免大图全像素统计开销
        h, w = img.shape[:2]
        step = max(1, min(h, w) // 160)
        sub = img[::step, ::step, :3].astype(np.float32)
        b_m = float(np.mean(sub[:, :, 0]))
        g_m = float(np.mean(sub[:, :, 1]))
        r_m = float(np.mean(sub[:, :, 2]))
        return (max(b_m, g_m, r_m) - min(b_m, g_m, r_m)) < diff_tol

    @classmethod
    def select_shell_gray(cls, img, channel_mode='auto'):
        """
        为金属亮框/腔体找边选择最干净的灰度通道。
        - 'auto': 若图像中性或单通道则用标准灰度；若存在偏色且多通道均含有效亮框信号，
          自动选过曝溢光（>=245）比例最低的有效通道，避免色散/青蓝晕染拉粗亮框；
          若是纯单色 LED（仅单通道有信号），绝不会误选死黑通道。
        返回: (gray_u8, ch_name)
        """
        if img is None or img.size == 0:
            return img, 'gray'
        if len(img.shape) < 3 or img.shape[2] < 3:
            return img, 'gray'
        cm = str(channel_mode or 'auto').lower()
        if cm == 'r':
            return img[:, :, 2].copy(), 'R'
        if cm == 'g':
            return img[:, :, 1].copy(), 'G'
        if cm == 'b':
            return img[:, :, 0].copy(), 'B'
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if cm == 'gray' or cls._is_color_neutral(img):
            return gray, 'gray'

        h, w = img.shape[:2]
        step = max(1, min(h, w) // 180)
        sub = img[::step, ::step, :3]
        cands = [('B', sub[:, :, 0], 0), ('G', sub[:, :, 1], 1), ('R', sub[:, :, 2], 2)]
        p98_map = {}
        sat_map = {}
        for name, ch, _ in cands:
            p98_map[name] = float(np.percentile(ch, 98))
            sat_map[name] = float(np.mean(ch >= 245))
        max_p98 = max(p98_map.values())
        if max_p98 < 40.0:
            return gray, 'gray'
        valid = [c for c in cands if p98_map[c[0]] >= max(60.0, 0.55 * max_p98)]
        if not valid:
            return gray, 'gray'
        # 若仅 1 个通道有效（纯单色 LED），直接选该通道
        if len(valid) == 1:
            n_best, _, idx_best = valid[0]
            return img[:, :, idx_best].copy(), n_best
        # 多通道有效时，选溢光/过曝面积最小的通道；若差异极小则优先标准灰度降噪
        best = min(valid, key=lambda c: (sat_map[c[0]], 0 if c[0] == 'G' else 1))
        g_sat = float(np.mean(gray[::step, ::step] >= 245))
        if (g_sat - sat_map[best[0]]) < 0.008 and max(sat_map.values()) - min(sat_map[c[0]] for c in valid) < 0.015:
            return gray, 'gray'
        return img[:, :, best[2]].copy(), best[0]

    @classmethod
    def select_pin_gray(cls, img, roi_mask=None, channel_mode='auto', preferred_channel=None):
        """
        为腔内 Pin 针提取选择信噪比最高的灰度通道（不假设固定色偏）。
        优先采用增益单调动态跨度评分，避免偏暗弱通道因底噪/塑胶起伏同步变小而反超主亮通道；
        对 G 通道给予轻微 Bayer 锐度加权（1.06x）；若提供 preferred_channel，
        在评分接近时保持与模板一致的通道，仅在光源色偏明显变化时自动切换。
        返回: (gray_u8, ch_name)
        """
        if img is None or img.size == 0:
            return img, 'gray'
        if len(img.shape) < 3 or img.shape[2] < 3:
            return img, 'gray'
        cm = str(channel_mode or 'auto').lower()
        if cm == 'r':
            return img[:, :, 2].copy(), 'R'
        if cm == 'g':
            return img[:, :, 1].copy(), 'G'
        if cm == 'b':
            return img[:, :, 0].copy(), 'B'
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if cm == 'gray' or cls._is_color_neutral(img):
            return gray, 'gray'

        valid_mask = (roi_mask > 0) if (roi_mask is not None and np.any(roi_mask > 0)) else None
        pref = str(preferred_channel or '').strip()
        candidates = [
            ('gray', gray, 1.04),
            ('G', img[:, :, 1], 1.06),  # RGGB Bayer 绿像素密度 2x，细针更锐利
            ('B', img[:, :, 0], 1.00),
            ('R', img[:, :, 2], 1.00),
        ]
        best_name, best_arr, best_score = 'gray', gray, -1.0
        for name, arr, bonus in candidates:
            if valid_mask is not None:
                vals = arr[valid_mask]
            else:
                h, w = arr.shape[:2]
                step = max(1, min(h, w) // 160)
                vals = arr[::step, ::step].ravel()
            if vals.size < 16:
                continue
            if vals.size > 120000:
                stride = max(1, vals.size // 120000)
                vals = vals[::stride]
            vf = vals.astype(np.float32)
            p50 = float(np.median(vf))
            # 混合 p99.5/p99.8/p99.9：既覆盖细针主体，也能捕捉极稀疏小针(0.1%面积)
            p995, p998, p999 = [float(x) for x in np.percentile(vf, [99.5, 99.8, 99.9])]
            p_hi = 0.35 * p995 + 0.35 * p998 + 0.30 * p999
            span = max(0.0, p_hi - p50)
            mad = float(np.median(np.abs(vf - p50))) * 1.4826
            # 增益单调评分：同比例衰减的暗通道不会因 mad 同步缩小而反超主亮通道
            pref_bonus = 1.12 if (pref and name == pref) else 1.0
            score = ((span ** 1.5) / max(span + 2.0 * mad, 1.0)) * bonus * pref_bonus
            if score > best_score:
                best_score = score
                best_name = name
                best_arr = arr
        return (best_arr.copy() if best_name != 'gray' else best_arr), best_name

    @staticmethod
    def compute_tophat(gray, pin_radius_px=4.0):
        """
        尺度不变形态学白顶帽（局部背景扣除）：消除光照不均/暗角/塑胶底色漂移，突出局部小亮点针尖。
        对高分辨率大图自动采用降采样开运算估背景，既支持超高分辨率粗大功率针不空心，又提速 5~10 倍。
        """
        if gray is None or gray.size == 0:
            return gray
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        pr = max(1.5, float(pin_radius_px))
        h, w = gray.shape[:2]
        if pr > 6.0 and min(h, w) >= 120:
            ds = min(1.0, 6.0 / pr)
            sw = max(24, int(round(w * ds)))
            sh = max(24, int(round(h * ds)))
            small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            k_ds = int(round(max(7.0, min(35.0, pr * ds * 4.5))))
            if k_ds % 2 == 0:
                k_ds += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ds, k_ds))
            bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
            bg_up = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
            th = cv2.subtract(gray, bg_up)
        else:
            k = int(round(max(7.0, min(51.0, pr * 4.5))))
            if k % 2 == 0:
                k += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        # 高分辨率下轻微高斯平滑，融合单颗金属针尖表面机加工微纹理产生的分裂噪点
        if pr >= 9.0:
            sig = float(np.clip((pr - 7.0) * 0.14, 0.5, 1.8))
            th = cv2.GaussianBlur(th, (0, 0), sigmaX=sig, sigmaY=sig)
        return th

    @staticmethod
    def _estimate_corner_fov_mask(img):
        """
        检测是否存在圆形镜头暗角（四角死黑）。
        仅当四个角块均接近死黑（中位数<=12）且画面中心/亮部明显更亮时，
        估计有效内接圆掩膜，用于剔除贴近圆形暗角边缘的残缺邻腔。
        """
        h, w = img.shape[:2]
        if len(img.shape) == 3:
            max_ch = np.max(img[:, :, :3], axis=2)
        else:
            max_ch = img
        ps = max(3, min(h, w) // 16)
        corners = [
            max_ch[:ps, :ps],
            max_ch[:ps, w - ps:],
            max_ch[h - ps:, :ps],
            max_ch[h - ps:, w - ps:],
        ]
        if not all(float(np.median(c)) <= 12.0 for c in corners):
            return np.full((h, w), 255, dtype=np.uint8), False
        if float(np.percentile(max_ch, 90)) < 60.0:
            return np.full((h, w), 255, dtype=np.uint8), False

        # 从四个角沿对角线向中心扫描首个明显非黑像素，估计暗角圆半径
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        radii = []
        for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            steps = int(np.hypot(cx - sx, cy - sy))
            if steps < 4:
                continue
            xs = np.linspace(sx, cx, steps).astype(np.int32)
            ys = np.linspace(sy, cy, steps).astype(np.int32)
            vals = max_ch[ys, xs]
            hits = np.where(vals > 20)[0]
            if hits.size > 0:
                hi = int(hits[0])
                r_hit = float(np.hypot(xs[hi] - cx, ys[hi] - cy))
                if r_hit > 0.25 * min(h, w):
                    radii.append(r_hit)
        # 需至少2个角存在亮弧（防止纯黑背景干扰），取较大值保守内缩2px
        if len(radii) < 2:
            return np.full((h, w), 255, dtype=np.uint8), False
        r_est = max(radii)
        max_corner_r = float(np.hypot(cx, cy))
        if r_est >= 0.96 * max_corner_r:
            return np.full((h, w), 255, dtype=np.uint8), False
        yy, xx = np.ogrid[:h, :w]
        margin = max(2.0, 0.015 * min(h, w))
        mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= max(4.0, r_est - margin) ** 2).astype(np.uint8) * 255
        return mask, True

    @staticmethod
    def _normalize_min_area_rect(rect):
        """将 cv2.minAreaRect 规范化为 rw >= rh 且 angle_deg ∈ [-45, 45]（或竖置腔体自动对齐）。"""
        (cx, cy), (rw, rh), ang = rect
        rw, rh, ang = float(rw), float(rh), float(ang)
        if rw < rh:
            rw, rh = rh, rw
            ang += 90.0
        while ang > 90.0:
            ang -= 180.0
        while ang <= -90.0:
            ang += 180.0
        return cx, cy, rw, rh, ang

    def find_complete_cavity(self, img, tmpl_cavity=None, channel_mode='auto', max_angle_deg=15.0, roi_hint=None):
        """
        全图（或指定 roi_hint 内）自动寻找被闭合亮金属框完整包围的深黑圆角矩形腔体。
        天然忽略：
        - 上下大块实心死白反光区（无内部暗孔洞）
        - 贴近图像边界或圆形暗角边缘被切掉一半的残缺邻腔
        - 内部发亮的浅色金属反光槽
        返回 dict: {'cx','cy','w','h','angle_deg','box','quad','score','rim_thresh','shell_ch','contour'} 或 None
        """
        if img is None or img.size == 0:
            return None
        h_img, w_img = img.shape[:2]
        ox = oy = 0
        work = img
        if roi_hint is not None:
            rx, ry, rw_h, rh_h = self._clip_box(roi_hint, w_img, h_img)
            if rw_h >= 20 and rh_h >= 20 and (rw_h < w_img or rh_h < h_img):
                work = img[ry:ry + rh_h, rx:rx + rw_h]
                ox, oy = rx, ry

        wh, ww = work.shape[:2]
        # 超大工业相机图像（如 5MP~50MP）：先在 <=1200px 降采样图上做粗找腔（提速 ~10x），
        # 随后由 fit_cavity_edges_caliper 在原始全分辨率上做亚像素四边精拟合。
        if max(ww, wh) > 1400:
            ds = 1200.0 / float(max(ww, wh))
            work_ds = cv2.resize(
                work,
                (max(32, int(round(ww * ds))), max(32, int(round(wh * ds)))),
                interpolation=cv2.INTER_AREA,
            )
            tpl_ds = None
            if tmpl_cavity:
                tpl_ds = dict(tmpl_cavity)
                tpl_ds['cx'] = (float(tmpl_cavity['cx']) - ox) * ds
                tpl_ds['cy'] = (float(tmpl_cavity['cy']) - oy) * ds
                tpl_ds['w'] = float(tmpl_cavity['w']) * ds
                tpl_ds['h'] = float(tmpl_cavity['h']) * ds
            res_ds = self.find_complete_cavity(
                work_ds, tmpl_cavity=tpl_ds, channel_mode=channel_mode,
                max_angle_deg=max_angle_deg, roi_hint=None
            )
            if res_ds is None:
                return None
            inv = 1.0 / ds
            bx_d, by_d, bw_d, bh_d = res_ds['box']
            res_ds['cx'] = float(res_ds['cx']) * inv + ox
            res_ds['cy'] = float(res_ds['cy']) * inv + oy
            res_ds['w'] = float(res_ds['w']) * inv
            res_ds['h'] = float(res_ds['h']) * inv
            res_ds['box'] = (
                int(round(bx_d * inv)) + ox,
                int(round(by_d * inv)) + oy,
                max(1, int(round(bw_d * inv))),
                max(1, int(round(bh_d * inv))),
            )
            res_ds['quad'] = [[float(px) * inv + ox, float(py) * inv + oy] for px, py in res_ds['quad']]
            if res_ds.get('contour') is not None:
                cnt_f = res_ds['contour'].astype(np.float64) * inv
                cnt_f[:, :, 0] += ox
                cnt_f[:, :, 1] += oy
                res_ds['contour'] = np.round(cnt_f).astype(np.int32)
            return res_ds

        shell_gray, shell_ch = self.select_shell_gray(work, channel_mode=channel_mode)
        fov_mask, has_vignette = self._estimate_corner_fov_mask(work)

        blurred = cv2.GaussianBlur(shell_gray, (3, 3), 0)
        otsu_t, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        p80 = float(np.percentile(blurred, 80))
        p88 = float(np.percentile(blurred, 88))
        thresh_ladder = []
        for t in (max(120.0, min(230.0, p85)) if (p85 := 0.5 * (p80 + p88)) else 160.0,
                  max(90.0, min(225.0, float(otsu_t))),
                  max(65.0, min(190.0, float(otsu_t) * 0.78)),
                  150.0, 115.0, 195.0):
            ti = int(round(t))
            if ti not in thresh_ladder and 40 <= ti <= 245:
                thresh_ladder.append(ti)

        # 轻微闭运算修补亮环 1~2px 小缺口
        ck = max(3, int(round(min(ww, wh) * 0.012)))
        if ck % 2 == 0:
            ck += 1
        ck = min(ck, 7)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ck, ck))
        border_margin = max(2, int(round(min(ww, wh) * 0.01)))

        tpl_area = float(tmpl_cavity['w'] * tmpl_cavity['h']) if tmpl_cavity else 0.0
        tpl_ar = (float(tmpl_cavity['w']) / max(float(tmpl_cavity['h']), 1.0)) if tmpl_cavity else 0.0
        tpl_ang = float(tmpl_cavity.get('angle_deg', 0.0)) if tmpl_cavity else 0.0
        tpl_cx = float(tmpl_cavity['cx']) - ox if tmpl_cavity else ww / 2.0
        tpl_cy = float(tmpl_cavity['cy']) - oy if tmpl_cavity else wh / 2.0

        best = None
        for thr in thresh_ladder:
            _, bmask = cv2.threshold(blurred, thr, 255, cv2.THRESH_BINARY)
            bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            cnts, hier = cv2.findContours(bmask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts or hier is None:
                continue

            for idx, c in enumerate(cnts):
                # RETR_CCOMP: parent != -1 表示被白色闭合金属框包围的内部暗孔洞
                if hier[0][idx][3] == -1:
                    continue
                area = float(cv2.contourArea(c))
                min_a = max(120.0, 0.015 * ww * wh) if not tmpl_cavity else max(80.0, 0.45 * tpl_area)
                max_a = 0.90 * ww * wh if not tmpl_cavity else 1.85 * tpl_area
                if area < min_a or area > max_a:
                    continue

                bx, by, bw, bh = cv2.boundingRect(c)
                if bw < 16 or bh < 12:
                    continue
                # 贴图像四边 -> 残缺腔体直接剔除
                if bx <= border_margin or by <= border_margin or (bx + bw) >= (ww - border_margin) or (by + bh) >= (wh - border_margin):
                    continue

                # 圆形暗角边缘检查：腔体四角必须位于有效 FOV 圆内
                if has_vignette:
                    pts_check = c.reshape(-1, 2)
                    in_fov = np.mean(fov_mask[pts_check[:, 1], pts_check[:, 0]] > 0)
                    if in_fov < 0.98:
                        continue

                rcx, rcy, rw, rh, ang = self._normalize_min_area_rect(cv2.minAreaRect(c))
                if rw < 14 or rh < 10:
                    continue
                # 角度约束：无 180° 反装，仅轻微工装偏转
                ang_limit = float(max_angle_deg) if tmpl_cavity else max(25.0, float(max_angle_deg))
                if abs(ang - tpl_ang) > ang_limit:
                    continue

                rect_area = rw * rh
                rectangularity = area / max(rect_area, 1.0)
                if rectangularity < 0.72:
                    continue
                ar = rw / max(rh, 1.0)
                if ar > 6.5:
                    continue
                if tmpl_cavity:
                    ar_diff = abs(ar - tpl_ar) / max(tpl_ar, 0.1)
                    if ar_diff > 0.25:
                        continue

                # 检查腔内确实是深暗背景、紧贴孔洞外沿确实是完整亮金属环
                pad_r = max(1, min(6, int(round(min(bw, bh) * 0.04))))
                x1 = max(0, bx - pad_r)
                y1 = max(0, by - pad_r)
                x2 = min(ww, bx + bw + pad_r)
                y2 = min(wh, by + bh + pad_r)
                patch_m = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                cv2.drawContours(patch_m, [c - np.array([[[x1, y1]]])], -1, 255, -1)
                patch_g = shell_gray[y1:y2, x1:x2]
                patch_b = bmask[y1:y2, x1:x2]
                in_vals = patch_g[patch_m > 0]
                if in_vals.size < 20:
                    continue
                in_med = float(np.median(in_vals))

                ring_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pad_r + 1, 2 * pad_r + 1))
                ring_m = (cv2.dilate(patch_m, ring_k) > 0) & (patch_m == 0)
                if not np.any(ring_m):
                    continue
                rim_bright_ratio = float(np.mean(patch_b[ring_m] > 0))
                rim_med = float(np.median(patch_g[ring_m]))
                if rim_bright_ratio < 0.68 or in_med > max(95.0, 0.52 * rim_med):
                    continue
                contrast = max(0.0, rim_med - in_med)
                if contrast < 45.0:
                    continue

                # 综合评分
                score = rectangularity * rim_bright_ratio * (contrast / 255.0)
                if tmpl_cavity:
                    area_sim = 1.0 - min(1.0, abs(area - tpl_area) / max(tpl_area, 1.0))
                    ar_sim = 1.0 - min(1.0, abs(ar - tpl_ar) / max(tpl_ar, 0.1))
                    dist_norm = np.hypot(rcx - tpl_cx, rcy - tpl_cy) / max(np.hypot(ww, wh), 1.0)
                    score *= (0.45 + 0.35 * area_sim + 0.20 * ar_sim) * max(0.5, 1.0 - 0.5 * dist_norm)
                else:
                    # 建模无模板时偏向面积较大且靠近视野中心的完整主腔
                    area_frac = min(0.55, area / max(float(ww * wh), 1.0))
                    center_d = np.hypot(rcx - ww / 2.0, rcy - wh / 2.0) / max(np.hypot(ww, wh), 1.0)
                    score *= np.sqrt(max(area_frac, 0.01)) * max(0.6, 1.0 - 0.6 * center_d)

                if best is None or score > best['score']:
                    quad = cv2.boxPoints(((rcx + ox, rcy + oy), (rw, rh), ang)).astype(np.float64)
                    best = {
                        'cx': rcx + ox,
                        'cy': rcy + oy,
                        'w': rw,
                        'h': rh,
                        'angle_deg': ang,
                        'box': (bx + ox, by + oy, bw, bh),
                        'quad': quad.tolist(),
                        'score': float(score),
                        'rectangularity': float(rectangularity),
                        'rim_ratio': float(rim_bright_ratio),
                        'contrast': float(contrast),
                        'rim_thresh': int(thr),
                        'shell_ch': shell_ch,
                        'contour': (c + np.array([[[ox, oy]]])),
                    }
        return best

    @staticmethod
    def _fit_line_ransac_1d(s_coords, n_coords, tol=1.5):
        """
        对单条腔壁卡尺点 (沿边坐标 s, 法向坐标 n) 做确定性鲁棒直线拟合 n = k*s + b。
        自动剔除上下壁向内凸出的金属弹片/缺口等离群点，返回 (slope, intercept, inlier_mask)。
        """
        s = np.asarray(s_coords, dtype=np.float64)
        n = np.asarray(n_coords, dtype=np.float64)
        m = s.size
        if m < 3:
            return 0.0, float(np.median(n)) if m > 0 else 0.0, np.ones(m, dtype=bool)

        # 确定性成对采样（覆盖前后半段大跨度点对，零随机性、可复现）
        best_inliers = None
        best_score = -1.0
        span = max(float(np.ptp(s)), 1.0)
        idx_all = np.arange(m)
        step = max(1, m // 14)
        sub_idx = idx_all[::step]
        for ii in range(len(sub_idx)):
            i = sub_idx[ii]
            for jj in range(ii + 1, len(sub_idx)):
                j = sub_idx[jj]
                ds = s[j] - s[i]
                if abs(ds) < 0.25 * span:
                    continue
                k = (n[j] - n[i]) / ds
                if abs(k) > 0.35:
                    continue
                b = n[i] - k * s[i]
                resid = np.abs(n - (k * s + b))
                inl = resid <= tol
                cnt = int(np.sum(inl))
                if cnt < 3:
                    continue
                sc = cnt - float(np.sum(resid[inl])) / max(tol * m, 1.0)
                if sc > best_score:
                    best_score = sc
                    best_inliers = inl

        if best_inliers is None or int(np.sum(best_inliers)) < 3:
            med = float(np.median(n))
            mad = float(np.median(np.abs(n - med))) * 1.4826
            best_inliers = np.abs(n - med) <= max(tol, 2.0 * mad)
            if int(np.sum(best_inliers)) < 2:
                return 0.0, med, np.ones(m, dtype=bool)

        # Huber IRLS 精修
        si, ni = s[best_inliers], n[best_inliers]
        w = np.ones(si.size, dtype=np.float64)
        k, b = 0.0, float(np.median(ni))
        for _ in range(5):
            sw = float(np.sum(w))
            if sw <= 1e-9:
                break
            sm = float(np.sum(w * si) / sw)
            nm = float(np.sum(w * ni) / sw)
            denom = float(np.sum(w * (si - sm) ** 2))
            k = float(np.sum(w * (si - sm) * (ni - nm)) / denom) if denom > 1e-9 else 0.0
            b = nm - k * sm
            r = np.abs(ni - (k * si + b))
            w = np.where(r <= tol * 0.6, 1.0, (tol * 0.6) / np.maximum(r, 1e-6))
        final_inl = np.abs(n - (k * s + b)) <= max(tol, 1.2)
        return float(k), float(b), final_inl

    @classmethod
    def fit_cavity_edges_caliper(cls, shell_gray, rect_info):
        """
        基于一维一阶梯度峰值（3点抛物线亚像素插值）+ RANSAC/Huber 正交四边拟合，
        对粗定位腔体做抗光照漂移、抗弹片干扰的亚像素精定位。
        返回更新后的 pose dict: {'cx','cy','w','h','angle_deg','quad','inlier_ratio','box'}
        """
        h_img, w_img = shell_gray.shape[:2]
        cx0 = float(rect_info['cx'])
        cy0 = float(rect_info['cy'])
        rw0 = float(rect_info['w'])
        rh0 = float(rect_info['h'])
        ang0 = float(rect_info['angle_deg'])
        th0 = float(np.radians(ang0))
        ux, uy = float(np.cos(th0)), float(np.sin(th0))  # 腔体长轴单位向量
        vx, vy = -uy, ux                                   # 腔体短轴单位向量

        gf = cv2.GaussianBlur(shell_gray.astype(np.float32), (3, 3), 0.7)
        search_in = max(4.0, min(14.0, 0.14 * min(rw0, rh0)))
        search_out = max(4.0, min(12.0, 0.14 * min(rw0, rh0)))
        n_steps = int(np.ceil((search_in + search_out) * 2.0)) + 1
        d_samples = np.linspace(-search_in, search_out, n_steps, dtype=np.float32)  # <0 腔内, >0 腔外亮框
        step_ds = float(d_samples[1] - d_samples[0]) if n_steps > 1 else 0.5

        def _sample_wall(wall_len, half_n, tx, ty, nx, ny):
            # 跳过两端圆角各 16%
            s_max = max(2.0, 0.5 * wall_len * 0.68)
            n_rays = int(np.clip(round(wall_len * 0.45), 14, 56))
            s_vals = np.linspace(-s_max, s_max, n_rays, dtype=np.float32)
            # 向量化构造 (n_rays, n_steps) 采样网格
            S = s_vals[:, None]
            D = d_samples[None, :]
            map_x = (cx0 + S * tx + (half_n + D) * nx).astype(np.float32)
            map_y = (cy0 + S * ty + (half_n + D) * ny).astype(np.float32)
            valid_ray = (
                (map_x[:, 0] >= 1) & (map_x[:, 0] < w_img - 2) &
                (map_x[:, -1] >= 1) & (map_x[:, -1] < w_img - 2) &
                (map_y[:, 0] >= 1) & (map_y[:, 0] < h_img - 2) &
                (map_y[:, -1] >= 1) & (map_y[:, -1] < h_img - 2)
            )
            profiles = cv2.remap(gf, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # 暗->亮一阶中心差分梯度（沿向外法向）
            grad = 0.5 * (profiles[:, 2:] - profiles[:, :-2])
            s_hits, n_hits = [], []
            for ri in range(n_rays):
                if not valid_ray[ri]:
                    continue
                g = grad[ri]
                if g.size < 3:
                    continue
                pk = int(np.argmax(g))
                gv = float(g[pk])
                # 最低梯度要求（自适应于该射线自身对比度，抗曝光衰减）
                p_span = float(np.max(profiles[ri]) - np.min(profiles[ri]))
                if gv < max(6.0, 0.08 * p_span) or p_span < 35.0:
                    continue
                sub = 0.0
                if 0 < pk < g.size - 1:
                    gm, gp = float(g[pk - 1]), float(g[pk + 1])
                    denom = gm - 2.0 * gv + gp
                    if abs(denom) > 1e-6:
                        sub = float(np.clip(0.5 * (gm - gp) / denom, -0.5, 0.5))
                d_peak = float(d_samples[pk + 1]) + sub * step_ds
                s_hits.append(float(s_vals[ri]))
                n_hits.append(float(half_n + d_peak))
            return np.array(s_hits, dtype=np.float64), np.array(n_hits, dtype=np.float64), n_rays

        # 四条边: top (-v), bottom (+v), left (-u), right (+u)
        walls = {
            'top':    _sample_wall(rw0, 0.5 * rh0, ux, uy, -vx, -vy),
            'bottom': _sample_wall(rw0, 0.5 * rh0, ux, uy,  vx,  vy),
            'left':   _sample_wall(rh0, 0.5 * rw0, vx, vy, -ux, -uy),
            'right':  _sample_wall(rh0, 0.5 * rw0, vx, vy,  ux,  uy),
        }

        tol = max(1.2, min(8.0, 0.008 * min(rw0, rh0)))
        d_theta_list = []
        d_weight_list = []
        wall_fits = {}
        total_inl = 0
        total_rays = 0
        for name, (sh, nh, n_rays) in walls.items():
            total_rays += n_rays
            if sh.size < 4:
                wall_fits[name] = None
                continue
            k, b, inl = cls._fit_line_ransac_1d(sh, nh, tol=tol)
            n_inl = int(np.sum(inl))
            total_inl += n_inl
            wall_fits[name] = (sh[inl], nh[inl], k, b, n_inl)
            if n_inl >= 4:
                # 统一转成绕图像顺时针的小角度增量 d_theta
                if name == 'bottom':
                    d_th = float(np.arctan(k))
                elif name == 'top':
                    d_th = float(np.arctan(-k))
                elif name == 'left':
                    d_th = float(np.arctan(k))
                else:  # right
                    d_th = float(np.arctan(-k))
                span = float(np.ptp(sh[inl]))
                if span > 4.0:
                    d_theta_list.append(d_th)
                    d_weight_list.append(n_inl * span)

        if any(wall_fits[k] is None or wall_fits[k][4] < 4 for k in ('top', 'bottom', 'left', 'right')):
            quad = cv2.boxPoints(((cx0, cy0), (rw0, rh0), ang0)).astype(np.float64)
            return {
                'cx': cx0, 'cy': cy0, 'w': rw0, 'h': rh0, 'angle_deg': ang0,
                'quad': quad.tolist(), 'box': rect_info['box'],
                'inlier_ratio': float(total_inl / max(total_rays, 1)),
                'caliper_ok': False,
            }

        if d_theta_list:
            d_th_final = float(np.sum(np.array(d_theta_list) * np.array(d_weight_list)) / max(sum(d_weight_list), 1e-9))
            d_th_final = float(np.clip(d_th_final, -np.radians(10.0), np.radians(10.0)))
        else:
            d_th_final = 0.0

        th1 = th0 + d_th_final
        u1x, u1y = float(np.cos(th1)), float(np.sin(th1))
        v1x, v1y = -u1y, u1x

        # 将各边内点转换回全局 (x,y) 再投影到正交新轴 (u1, v1)，取中位数得精确四边位置
        def _wall_proj(name, tx, ty, nx, ny, ax_x, ax_y):
            si, ni = wall_fits[name][0], wall_fits[name][1]
            px = cx0 + si * tx + ni * nx
            py = cy0 + si * ty + ni * ny
            return float(np.median((px - cx0) * ax_x + (py - cy0) * ax_y))

        v_top = _wall_proj('top', ux, uy, -vx, -vy, v1x, v1y)
        v_bot = _wall_proj('bottom', ux, uy, vx, vy, v1x, v1y)
        u_left = _wall_proj('left', vx, vy, -ux, -uy, u1x, u1y)
        u_right = _wall_proj('right', vx, vy, ux, uy, u1x, u1y)

        rw1 = max(8.0, u_right - u_left)
        rh1 = max(8.0, v_bot - v_top)
        # 安全保护：防止极端异常拟合偏离粗定位过大
        if abs(rw1 - rw0) > 0.25 * rw0 or abs(rh1 - rh0) > 0.25 * rh0:
            quad = cv2.boxPoints(((cx0, cy0), (rw0, rh0), ang0)).astype(np.float64)
            return {
                'cx': cx0, 'cy': cy0, 'w': rw0, 'h': rh0, 'angle_deg': ang0,
                'quad': quad.tolist(), 'box': rect_info['box'],
                'inlier_ratio': float(total_inl / max(total_rays, 1)),
                'caliper_ok': False,
            }

        cu = 0.5 * (u_left + u_right)
        cv_v = 0.5 * (v_top + v_bot)
        cx1 = cx0 + cu * u1x + cv_v * v1x
        cy1 = cy0 + cu * u1y + cv_v * v1y
        ang1 = float(np.degrees(th1))

        # 顺时针四角: TL, TR, BR, BL
        hw, hh = 0.5 * rw1, 0.5 * rh1
        quad = np.array([
            [cx1 - hw * u1x - hh * v1x, cy1 - hw * u1y - hh * v1y],
            [cx1 + hw * u1x - hh * v1x, cy1 + hw * u1y - hh * v1y],
            [cx1 + hw * u1x + hh * v1x, cy1 + hw * u1y + hh * v1y],
            [cx1 - hw * u1x + hh * v1x, cy1 - hw * u1y + hh * v1y],
        ], dtype=np.float64)
        bx1 = int(np.floor(np.min(quad[:, 0])))
        by1 = int(np.floor(np.min(quad[:, 1])))
        bx2 = int(np.ceil(np.max(quad[:, 0])))
        by2 = int(np.ceil(np.max(quad[:, 1])))
        return {
            'cx': float(cx1), 'cy': float(cy1),
            'w': float(rw1), 'h': float(rh1),
            'angle_deg': float(ang1),
            'quad': quad.tolist(),
            'box': (max(0, bx1), max(0, by1), max(1, bx2 - bx1), max(1, by2 - by1)),
            'inlier_ratio': float(total_inl / max(total_rays, 1)),
            'caliper_ok': True,
        }

    @staticmethod
    def _rectify_cavity(img, cavity_pose, cav_w, cav_h, pad):
        """将倾斜腔体按刚体旋正裁切到标准水平小图，返回 (rect_img, M_to_rect, M_to_orig)。"""
        cx = float(cavity_pose['cx'])
        cy = float(cavity_pose['cy'])
        ang = float(cavity_pose['angle_deg'])
        out_w = max(16, int(round(cav_w + 2 * pad)))
        out_h = max(16, int(round(cav_h + 2 * pad)))
        # OpenCV getRotationMatrix2D 逆时针为正；腔体长轴顺时针倾角为 ang -> 旋转 +ang 拉平
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        M[0, 2] += (out_w * 0.5) - cx
        M[1, 2] += (out_h * 0.5) - cy
        rect_img = cv2.warpAffine(
            img, M, (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        M_inv = cv2.invertAffineTransform(M)
        return rect_img, M, M_inv

    @staticmethod
    def _exclude_wall_connected_tabs(rect_img, interior_mask, cav_w, cav_h):
        """
        剔除与外圈亮铝框连通并向腔内伸出的金属弹片/卡扣反光（如上下壁居中/偏侧弹片），
        只作用于距腔壁 18% 以内的边缘带，绝不影响内部孤立 Pin 针。
        """
        if rect_img is None or interior_mask is None or not np.any(interior_mask):
            return interior_mask
        rh, rw = rect_img.shape[:2]
        gray = cv2.cvtColor(rect_img, cv2.COLOR_BGR2GRAY) if len(rect_img.shape) == 3 else rect_img
        in_vals = gray[interior_mask > 0]
        if in_vals.size < 16:
            return interior_mask
        step = max(1, in_vals.size // 40000)
        in_p50 = float(np.median(in_vals[::step]))

        # 铝框外缘矩形（以旋正图中心为腔心）
        wx1 = max(0, int(round(rw * 0.5 - 0.5 * cav_w)))
        wy1 = max(0, int(round(rh * 0.5 - 0.5 * cav_h)))
        wx2 = min(rw, int(round(rw * 0.5 + 0.5 * cav_w)))
        wy2 = min(rh, int(round(rh * 0.5 + 0.5 * cav_h)))
        wall_seed = np.ones((rh, rw), dtype=bool)
        s_in = max(2, int(round(0.015 * min(cav_w, cav_h))))
        if (wx2 - s_in) > (wx1 + s_in) and (wy2 - s_in) > (wy1 + s_in):
            wall_seed[wy1 + s_in:wy2 - s_in, wx1 + s_in:wx2 - s_in] = False
        rim_vals = gray[wall_seed]
        if rim_vals.size < 16:
            return interior_mask
        r_step = max(1, rim_vals.size // 40000)
        rim_hi = float(np.percentile(rim_vals[::r_step], 90))
        if rim_hi - in_p50 < 50.0:
            return interior_mask

        # 仅允许在距腔壁 max_depth 以内追踪弹片，防止极端图像误伤内部针群
        max_depth = max(4, int(round(0.18 * min(cav_w, cav_h))))
        band = np.ones((rh, rw), dtype=bool)
        if (wx2 - max_depth) > (wx1 + max_depth) and (wy2 - max_depth) > (wy1 + max_depth):
            band[wy1 + max_depth:wy2 - max_depth, wx1 + max_depth:wx2 - max_depth] = False

        # 略低的连通阈值，保证金属弹片根部轻微阴影/倒角仍与外框连成一体
        thr_tab = in_p50 + 0.36 * (rim_hi - in_p50)
        bright = ((gray.astype(np.float32) >= thr_tab) & band).astype(np.uint8)
        # 轻度闭运算桥接 1~3px 弹片根部暗缝
        ck = max(3, min(11, int(round(min(cav_w, cav_h) * 0.016)) | 1))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8))
        n_lbl, labels = cv2.connectedComponents(bright, connectivity=8)
        if n_lbl <= 1:
            return interior_mask
        seed_lbls = np.unique(labels[wall_seed & (labels > 0)])
        if seed_lbls.size == 0:
            return interior_mask
        tab_mask = np.isin(labels, seed_lbls).astype(np.uint8) * 255
        dil_r = max(2, min(14, int(round(0.012 * min(cav_w, cav_h)))))
        tab_mask = cv2.dilate(tab_mask, np.ones((2 * dil_r + 1, 2 * dil_r + 1), np.uint8))
        out_mask = interior_mask.copy()
        out_mask[tab_mask > 0] = 0
        # 安全兜底：若误清掉超过 50% 有效区域则回退原掩膜
        if cv2.countNonZero(out_mask) < 0.5 * cv2.countNonZero(interior_mask):
            return interior_mask
        return out_mask

    @staticmethod
    def _apply_affine_pts(M, pts):
        """pts: (N, 2) -> (N, 2) 浮点坐标变换。"""
        p = np.asarray(pts, dtype=np.float64)
        if p.size == 0:
            return p.reshape(0, 2)
        return (p @ M[:, :2].T) + M[:, 2]

    @staticmethod
    def _extract_tophat_blobs(
        tophat_img, interior_mask, a_min, snr_k=3.8, max_aspect=3.6,
        min_delta=10.0, max_area=None, rel_frac=0.44, reject_mask_border=False,
        stats_mask=None
    ):
        """
        在白顶帽图上基于鲁棒 MAD 噪声估计 + 相对峰值比例提取局部高亮 Pin 候选，
        并计算软权重亚像素质心与 4 维健康特征。
        """
        if tophat_img is None or tophat_img.size == 0:
            return []
        rh, rw = tophat_img.shape[:2]
        valid = (interior_mask > 0) if interior_mask is not None else np.ones((rh, rw), dtype=bool)
        s_valid = (stats_mask > 0) if (stats_mask is not None and np.any(stats_mask > 0)) else valid
        vals = tophat_img[s_valid]
        if vals.size < 16:
            return []
        if vals.size > 150000:
            vals = vals[::max(1, vals.size // 150000)]
        vals = vals.astype(np.float64)
        bg = float(np.median(vals))
        mad = float(np.median(np.abs(vals - bg))) * 1.4826
        sigma = max(mad, 2.0)
        p998 = float(np.percentile(vals, 99.8))
        rel_delta = float(rel_frac) * max(0.0, p998 - bg) if p998 > bg + min_delta else 0.0
        thr_val = bg + max(float(snr_k) * sigma, float(min_delta), rel_delta)
        # 上限保护：防止高对比度大图里 sigma 过大导致全黑
        if p998 > bg + min_delta:
            thr_val = min(thr_val, bg + 0.72 * (p998 - bg))

        mask = ((tophat_img.astype(np.float64) >= thr_val) & valid).astype(np.uint8) * 255
        if float(a_min) >= 6.0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            return []

        border_eroded = None
        if reject_mask_border and interior_mask is not None:
            border_eroded = cv2.erode((interior_mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)

        results = []
        a_min_f = max(1.0, float(a_min))
        for idx, c in enumerate(cnts):
            if hier[0][idx][3] != -1:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if border_eroded is not None:
                pts_c = c.reshape(-1, 2)
                if np.any(border_eroded[pts_c[:, 1], pts_c[:, 0]] == 0):
                    continue
            area = float(cv2.contourArea(c))
            if area < 1.0 and a_min_f < 5.0:
                area = float(cv2.countNonZero(mask[by:by + bh, bx:bx + bw]))
            if area < a_min_f:
                continue
            if max_area is not None and area > max_area:
                continue

            # 过滤水平/垂直长条形塑胶筋反光
            (_, _), (mrw, mrh), _ = cv2.minAreaRect(c)
            short_s = max(min(mrw, mrh), 1.0)
            long_s = max(mrw, mrh, 1.0)
            aspect = float(long_s / short_s) if area >= 5.0 else float(max(bw, bh) / max(min(bw, bh), 1.0))
            if aspect > float(max_aspect) and area >= 5.0:
                continue

            # 1px 外扩软权重扣底亚像素质心（抗 ±1px 阈值抖动）
            px1 = max(0, bx - 1)
            py1 = max(0, by - 1)
            px2 = min(rw, bx + bw + 1)
            py2 = min(rh, by + bh + 1)
            c_mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
            cv2.drawContours(c_mask, [c - np.array([[[px1, py1]]])], -1, 255, -1)
            dil_mask = cv2.dilate(c_mask, np.ones((3, 3), np.uint8), iterations=1)
            patch = tophat_img[py1:py2, px1:px2].astype(np.float64)
            ring = (dil_mask > 0) & (c_mask == 0)
            loc_bg = float(np.median(patch[ring])) if np.any(ring) else bg
            loc_bg = min(loc_bg, thr_val)
            w_arr = np.clip(patch - loc_bg, 0.0, None) * (dil_mask > 0)
            w_sum = float(np.sum(w_arr))
            if w_sum > 1e-6:
                ys, xs = np.indices(w_arr.shape, dtype=np.float64)
                cx = px1 + float(np.sum(w_arr * (xs + 0.5)) / w_sum)
                cy = py1 + float(np.sum(w_arr * (ys + 0.5)) / w_sum)
            else:
                cx = bx + bw * 0.5
                cy = by + bh * 0.5

            in_patch = patch[c_mask > 0]
            peak = float(np.max(in_patch) - bg) if in_patch.size > 0 else float(np.max(patch) - bg)
            snr = float(peak / max(sigma, 1.0))
            perim = float(cv2.arcLength(c, True))
            roundness = float(min(1.0, 4.0 * np.pi * area / max(perim * perim, 1.0))) if area >= 4.0 else 1.0
            results.append({
                'box': (bx, by, bw, bh),
                'cx': float(cx),
                'cy': float(cy),
                'area': float(area),
                'peak': float(peak),
                'snr': float(snr),
                'aspect': float(aspect),
                'roundness': float(roundness),
            })
        # 剔除紧贴大尺寸功率粗针边缘倒角的微小卫星反光碎点（绝不影响相邻独立 Pin）
        if len(results) >= 2:
            order = sorted(range(len(results)), key=lambda i: results[i]['area'], reverse=True)
            kept = []
            for i in order:
                bi = results[i]
                is_sat = False
                for kj in kept:
                    if bi['area'] >= 0.28 * kj['area']:
                        continue
                    kx, ky, kw, kh = kj['box']
                    pad_s = max(4.0, 0.45 * max(kw, kh))
                    if (kx - pad_s) <= bi['cx'] <= (kx + kw + pad_s) and (ky - pad_s) <= bi['cy'] <= (ky + kh + pad_s):
                        is_sat = True
                        break
                if not is_sat:
                    kept.append(bi)
            results = kept
        return results

    @staticmethod
    def _measure_pin_in_window(
        tophat_img, interior_mask, ex, ey, win_r, tpl_meta,
        global_sigma=2.5, snr_k=3.2, min_area_override=0.0
    ):
        """
        在理论坐标 (ex, ey) 的局部小窗内用自适应局部背景扣除 + 软权重高斯质心精测单颗针。
        即使针尖因轻度折弯变暗，也会尽量检出并如实返回较低的 snr 供健康度判定。
        min_area_override > 0 时额外强制单针最小核心面积下限（用于防止粗针窗误吸附侧面反光碎点）。
        """
        rh, rw = tophat_img.shape[:2]
        r_i = max(3, int(np.ceil(win_r)))
        x1 = max(0, int(np.floor(ex)) - r_i)
        y1 = max(0, int(np.floor(ey)) - r_i)
        x2 = min(rw, int(np.ceil(ex)) + r_i + 1)
        y2 = min(rh, int(np.ceil(ey)) + r_i + 1)
        if x2 - x1 < 3 or y2 - y1 < 3:
            return None

        patch = tophat_img[y1:y2, x1:x2].astype(np.float64)
        valid = (interior_mask[y1:y2, x1:x2] > 0) if interior_mask is not None else np.ones(patch.shape, dtype=bool)
        if not np.any(valid):
            return None

        v_vals = patch[valid]
        bg = float(np.median(v_vals))
        mad = float(np.median(np.abs(v_vals - bg))) * 1.4826
        sigma = max(mad, float(global_sigma) * 0.7, 1.8)

        tpl_area = float(tpl_meta.get('area', 9.0))
        tpl_aspect = float(tpl_meta.get('aspect', 1.2))
        tpl_peak = float(tpl_meta.get('peak', 80.0))
        # 允许抓到变暗至模板约 22% 的弱针（再用 snr_min_ratio 判为 weak）
        detect_delta = max(float(snr_k) * sigma, min(14.0, 0.22 * tpl_peak), 7.0)
        thr = bg + detect_delta

        mask = ((patch >= thr) & valid).astype(np.uint8) * 255
        if tpl_area >= 16.0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            return None

        ph, pw = patch.shape
        a_floor = max(1.0, 0.18 * tpl_area) if tpl_area >= 5.0 else 1.0
        if float(min_area_override) > 0.0:
            a_floor = max(a_floor, float(min_area_override))
        a_ceil = max(tpl_area * 5.0, tpl_area + 40.0)
        max_asp = max(3.6, tpl_aspect * 2.4)
        best = None
        for idx, c in enumerate(cnts):
            if hier[0][idx][3] != -1:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            area = float(cv2.contourArea(c))
            if area < 1.0:
                area = float(cv2.countNonZero(mask[by:by + bh, bx:bx + bw]))
            if area < a_floor or area > a_ceil:
                continue
            (_, _), (mrw, mrh), _ = cv2.minAreaRect(c)
            aspect = float(max(mrw, mrh, 1.0) / max(min(mrw, mrh), 1.0)) if area >= 5.0 else float(max(bw, bh) / max(min(bw, bh), 1.0))
            if aspect > max_asp and area >= 6.0:
                continue

            # 1px 外扩扣底软权重质心（先按单针局部半高宽 core_thr 剔除拖尾/插值晕边）
            px1, py1 = max(0, bx - 1), max(0, by - 1)
            px2, py2 = min(pw, bx + bw + 1), min(ph, by + bh + 1)
            c_mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
            cv2.drawContours(c_mask, [c - np.array([[[px1, py1]]])], -1, 255, -1)
            sub = patch[py1:py2, px1:px2]
            in_sub = sub[c_mask > 0]
            peak = float(np.max(in_sub) - bg) if in_sub.size > 0 else float(np.max(sub) - bg)
            core_thr = bg + max(detect_delta, 0.42 * max(peak, 0.0))
            core_mask = ((sub >= core_thr) & (c_mask > 0)).astype(np.uint8) * 255
            core_area = area
            if np.any(core_mask):
                c_cnts, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if c_cnts:
                    c_main = max(c_cnts, key=cv2.contourArea)
                    ca = float(cv2.contourArea(c_main))
                    if ca < 1.0:
                        ca = float(cv2.countNonZero(core_mask))
                    if ca >= 1.0:
                        core_area = ca
                        c_mask = np.zeros_like(core_mask)
                        cv2.drawContours(c_mask, [c_main], -1, 255, -1)
                        cbx, cby, cbw, cbh = cv2.boundingRect(c_main)
                        bx, by, bw, bh = px1 + cbx, py1 + cby, cbw, cbh
            dil_mask = cv2.dilate(c_mask, np.ones((3, 3), np.uint8), iterations=1)
            ring = (dil_mask > 0) & (c_mask == 0)
            loc_bg = float(np.median(sub[ring])) if np.any(ring) else bg
            loc_bg = min(loc_bg, core_thr)
            w_arr = np.clip(sub - loc_bg, 0.0, None) * (dil_mask > 0)
            w_sum = float(np.sum(w_arr))
            if w_sum > 1e-6:
                ys, xs = np.indices(w_arr.shape, dtype=np.float64)
                lcx = px1 + float(np.sum(w_arr * (xs + 0.5)) / w_sum)
                lcy = py1 + float(np.sum(w_arr * (ys + 0.5)) / w_sum)
            else:
                lcx, lcy = bx + bw * 0.5, by + bh * 0.5

            gx, gy = x1 + lcx, y1 + lcy
            dist_px = float(np.hypot(gx - ex, gy - ey))
            if dist_px > win_r * 1.08:
                continue
            if float(min_area_override) > 0.0 and core_area < float(min_area_override) * 0.85:
                continue
            snr = float(peak / max(global_sigma, 1.5))
            area_ratio = float(core_area / max(tpl_area, 1.0))
            log_a_pen = abs(float(np.log(max(area_ratio, 0.1))))
            cost = dist_px / max(win_r, 1.0) + 0.25 * log_a_pen + 0.10 * max(0.0, aspect - tpl_aspect)
            if best is None or cost < best['cost']:
                best = {
                    'box': (x1 + bx, y1 + by, bw, bh),
                    'cx': float(gx),
                    'cy': float(gy),
                    'area': float(core_area),
                    'area_ratio': float(area_ratio),
                    'peak': float(peak),
                    'snr': float(snr),
                    'aspect': float(aspect),
                    'dist_px': float(dist_px),
                    'cost': float(cost),
                }
        return best

    @staticmethod
    def _auto_split_coarse_fine(blobs):
        """
        自动检测 Pin 面积是否呈双峰分布且空间成侧向分组（例如左侧 40 细针 + 右侧 8 粗针）。
        若满足则返回 (coarse_blobs, fine_blobs)；否则返回 ([], blobs) 统一按单网格处理。
        """
        n = len(blobs)
        if n < 8:
            return [], list(blobs)
        order = sorted(range(n), key=lambda i: blobs[i]['area'])
        areas = [blobs[i]['area'] for i in order]
        best_gap = 0.0
        best_k = -1
        for k in range(max(4, int(n * 0.55)), n - 3):
            a_lo = max(areas[k - 1], 0.5)
            a_hi = areas[k]
            ratio = a_hi / a_lo
            n_big = n - k
            if ratio >= 1.55 and 4 <= n_big <= int(n * 0.40):
                if ratio > best_gap:
                    best_gap = ratio
                    best_k = k
        if best_k < 0:
            return [], list(blobs)
        fine = [blobs[i] for i in order[:best_k]]
        coarse = [blobs[i] for i in order[best_k:]]
        # 严格校验粗针全部位于同一侧（无同列/同行交错），避免把粗针区拦腰劈成一半粗针一半细针
        fx = np.array([b['cx'] for b in fine], dtype=np.float64)
        cx_arr = np.array([b['cx'] for b in coarse], dtype=np.float64)
        fy = np.array([b['cy'] for b in fine], dtype=np.float64)
        cy_arr = np.array([b['cy'] for b in coarse], dtype=np.float64)
        sep_x = (np.min(cx_arr) > np.max(fx)) or (np.max(cx_arr) < np.min(fx))
        sep_y = (np.min(cy_arr) > np.max(fy)) or (np.max(cy_arr) < np.min(fy))
        if sep_x or sep_y:
            return coarse, fine
        return [], list(blobs)

    @staticmethod
    def _estimate_pin_shift_in_rect(tpl_pts, cand_pts, max_shift_px, tol_px):
        """
        在已旋正腔体内通过 2D 平移投票 (Hough voting) 鲁棒估计整片针群相对腔体外壳的整体平移，
        确保即使外壳与针座整体错位十几个像素，也能准确锁定每一颗针。
        """
        t_arr = np.asarray(tpl_pts, dtype=np.float64)
        c_arr = np.asarray(cand_pts, dtype=np.float64)
        if t_arr.shape[0] == 0 or c_arr.shape[0] == 0:
            return 0.0, 0.0
        # 限制点数防止极端噪声图 O(N^2) 过大
        if c_arr.shape[0] > 180:
            c_arr = c_arr[:180]
        diffs = c_arr[None, :, :] - t_arr[:, None, :]  # (Nt, Nc, 2)
        dx = diffs[:, :, 0].ravel()
        dy = diffs[:, :, 1].ravel()
        keep = (np.abs(dx) <= max_shift_px) & (np.abs(dy) <= max_shift_px)
        dx, dy = dx[keep], dy[keep]
        if dx.size == 0:
            return 0.0, 0.0
        bin_sz = max(1.5, float(tol_px) * 0.85)
        bx = np.round(dx / bin_sz).astype(np.int32)
        by = np.round(dy / bin_sz).astype(np.int32)
        counts = {}
        for xk, yk in zip(bx.tolist(), by.tolist()):
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    key = (xk + ox, yk + oy)
                    counts[key] = counts.get(key, 0) + 1
        # 同票时偏向靠近 (0,0) 的平移（防周期性网格串列）
        best_key = max(counts.items(), key=lambda kv: (kv[1], -(kv[0][0] ** 2 + kv[0][1] ** 2)))[0]
        cx_est = best_key[0] * bin_sz
        cy_est = best_key[1] * bin_sz
        inl = (np.abs(dx - cx_est) <= max(tol_px, bin_sz * 1.4)) & (np.abs(dy - cy_est) <= max(tol_px, bin_sz * 1.4))
        if np.any(inl):
            return float(np.median(dx[inl])), float(np.median(dy[inl]))
        return float(cx_est), float(cy_est)

    @staticmethod
    def _nearest_pitch(pts, fallback=14.0):
        arr = np.asarray(pts, dtype=np.float64)
        if arr.shape[0] < 2:
            return float(fallback)
        diff = arr[:, None, :] - arr[None, :, :]
        dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        np.fill_diagonal(dmat, np.inf)
        nn = np.min(dmat, axis=1)
        valid = nn[np.isfinite(nn) & (nn > 1.5)]
        return float(np.percentile(valid, 20)) if valid.size > 0 else float(fallback)

    def _generate_auto_cavity_template(self, img, clipped_frames, pin_boxes, tmpl_params):
        """
        自动找腔建模：
        1. 支持 0 画框一键建模（全图自动锁唯一完整暗腔 -> 梯度卡尺 RANSAC 四边拟合 -> 旋正）
        2. 也支持用户可选画 pin_boxes（细针区）/ frame_boxes（粗针区）做确定性范围限定
        3. 自适应分通道 + 白顶帽局部对比度提针 + 4维健康基线（面积/SNR/峰值/长宽比）
        4. 输出与 pin_grid 完全兼容的 grid 结构，直接复用模板页行/列/单针拖拽微调与一键等距化
        """
        h_img, w_img = img.shape[:2]
        channel_mode = str(tmpl_params.get('channel_mode', 'auto')).lower()
        max_angle_deg = float(tmpl_params.get('max_angle_deg', 15.0))
        area_min = max(1.0, float(tmpl_params.get('area_min', 1)))
        user_coarse_min = max(0.0, float(tmpl_params.get('coarse_area_min', 0) or 0))
        coarse_area_min = user_coarse_min if user_coarse_min > 0.0 else area_min
        tmpl_params['area_min'] = int(round(area_min))
        tmpl_params['coarse_area_min'] = int(round(user_coarse_min))
        snr_k = float(tmpl_params.get('tophat_snr_k', 3.6))

        # 若用户画了框，先全图找腔；若全图找到多个或略偏，用画框范围校验
        raw_cav = self.find_complete_cavity(img, tmpl_cavity=None, channel_mode=channel_mode, max_angle_deg=max_angle_deg)
        if raw_cav is None:
            raise ValueError("未在图像中检测到被亮金属框完整包围的暗腔（请确认腔体完整未贴边，或切换至「粗针网格」模式）")

        shell_gray, shell_ch = self.select_shell_gray(img, channel_mode=channel_mode)
        cav_pose = self.fit_cavity_edges_caliper(shell_gray, raw_cav)
        cav_w = float(cav_pose['w'])
        cav_h = float(cav_pose['h'])
        pad = max(8, int(round(0.10 * min(cav_w, cav_h))))
        rect_img, M_to_rect, M_to_orig = self._rectify_cavity(img, cav_pose, cav_w, cav_h, pad)
        rh, rw = rect_img.shape[:2]

        # 构造内缩后的腔体有效掩膜（避开铝框亮壁及壁边向内伸出的金属弹片）
        wall_margin = max(2, int(round(0.075 * min(cav_w, cav_h))))
        wall_margin = min(wall_margin, max(4, int(min(cav_w, cav_h) * 0.14)))
        ix1 = max(0, int(round(pad + wall_margin)))
        iy1 = max(0, int(round(pad + wall_margin)))
        ix2 = min(rw, int(round(pad + cav_w - wall_margin)))
        iy2 = min(rh, int(round(pad + cav_h - wall_margin)))
        interior_mask = np.zeros((rh, rw), dtype=np.uint8)
        interior_mask[iy1:iy2, ix1:ix2] = 255
        interior_mask = self._exclude_wall_connected_tabs(rect_img, interior_mask, cav_w, cav_h)

        pin_gray, pin_ch = self.select_pin_gray(rect_img, roi_mask=interior_mask, channel_mode=channel_mode)
        est_pin_r = max(2.0, min(80.0, min(cav_w, cav_h) * 0.032))
        tophat = self.compute_tophat(pin_gray, pin_radius_px=est_pin_r)

        clipped_pins = []
        for pb in (pin_boxes or []):
            px, py, pw, ph = self._clip_box(pb, w_img, h_img)
            if pw >= 4 and ph >= 4:
                clipped_pins.append((px, py, pw, ph))

        def _boxes_to_rect_mask(boxes_list):
            m = np.zeros((rh, rw), dtype=np.uint8)
            for (bx, by, bw, bh) in boxes_list:
                corners = np.array([
                    [bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]
                ], dtype=np.float64)
                rc = np.round(self._apply_affine_pts(M_to_rect, corners)).astype(np.int32)
                cv2.fillConvexPoly(m, rc, 255)
            return m

        def _mask_out_coarse_zone(base_mask, c_list, pad_r):
            """屏蔽粗针周边与粗针簇包围区，防止粗针侧面反光在 0 框模式或二次补提时被误当成细针。"""
            m_out = base_mask.copy()
            if not c_list:
                return m_out
            for cb in c_list:
                cbx, cby, cbw, cbh = cb['box']
                pr_i = max(int(round(pad_r)), int(round(0.65 * max(cbw, cbh))))
                m_out[max(0, cby - pr_i):min(rh, cby + cbh + pr_i),
                      max(0, cbx - pr_i):min(rw, cbx + cbw + pr_i)] = 0
            if len(c_list) >= 2:
                dims = [max(cb['box'][2], cb['box'][3]) for cb in c_list]
                zp = max(int(round(pad_r)), int(round(0.55 * float(np.median(dims)))))
                zx1 = max(0, min(cb['box'][0] for cb in c_list) - zp)
                zy1 = max(0, min(cb['box'][1] for cb in c_list) - zp)
                zx2 = min(rw, max(cb['box'][0] + cb['box'][2] for cb in c_list) + zp)
                zy2 = min(rh, max(cb['box'][1] + cb['box'][3] for cb in c_list) + zp)
                m_out[zy1:zy2, zx1:zx2] = 0
            return m_out

        max_pin_area = max(60.0, 0.045 * cav_w * cav_h)
        auto_split_used = False
        if clipped_pins:
            f_mask = cv2.bitwise_and(_boxes_to_rect_mask(clipped_pins), interior_mask)
            if not np.any(f_mask):
                f_mask = _boxes_to_rect_mask(clipped_pins)
            fine_blobs = self._extract_tophat_blobs(
                tophat, f_mask, a_min=area_min, snr_k=snr_k, max_aspect=3.6,
                min_delta=10.0, max_area=max_pin_area, rel_frac=0.48, stats_mask=interior_mask
            )
            if clipped_frames:
                c_mask = cv2.bitwise_and(_boxes_to_rect_mask(clipped_frames), interior_mask)
                if not np.any(c_mask):
                    c_mask = _boxes_to_rect_mask(clipped_frames)
                coarse_blobs = self._extract_tophat_blobs(
                    tophat, c_mask, a_min=coarse_area_min, snr_k=snr_k, max_aspect=3.8,
                    min_delta=10.0, max_area=max_pin_area * 2.0, rel_frac=0.48, stats_mask=interior_mask
                )
            else:
                coarse_blobs = []
        else:
            all_blobs = self._extract_tophat_blobs(
                tophat, interior_mask, a_min=area_min, snr_k=snr_k, max_aspect=3.4,
                min_delta=12.0, max_area=max_pin_area, rel_frac=0.48, reject_mask_border=True
            )
            # 若高对比大图阈值偏严导致针数太少，温和放宽一次
            if len(all_blobs) < 4:
                all_blobs = self._extract_tophat_blobs(
                    tophat, interior_mask, a_min=max(1.0, area_min), snr_k=max(2.6, snr_k - 1.0),
                    max_aspect=3.6, min_delta=8.0, max_area=max_pin_area, rel_frac=0.30, reject_mask_border=True
                )
            if len(all_blobs) < 2:
                raise ValueError(
                    f"已自动定位到腔体({int(round(cav_w))}×{int(round(cav_h))}px, ch={pin_ch})，但腔内仅检出 {len(all_blobs)} 颗有效 Pin。"
                    "请调小「细针最小面积」或手动框选 Pin 区重试。"
                )
            if user_coarse_min > area_min:
                # 用户显式设置了粗针最小面积：直接按阈值分离粗针，并清除粗针区内所有小于该阈值的侧面反光
                c_cand = [b for b in all_blobs if b['area'] >= user_coarse_min]
                f_cand = [b for b in all_blobs if b['area'] < user_coarse_min]
                if c_cand and f_cand:
                    cz_mask = _mask_out_coarse_zone(interior_mask, c_cand, max(4.0, est_pin_r * 0.9))
                    f_clean = [
                        b for b in f_cand
                        if cz_mask[int(np.clip(round(b['cy']), 0, rh - 1)), int(np.clip(round(b['cx']), 0, rw - 1))] > 0
                    ]
                    if f_clean:
                        coarse_blobs, fine_blobs = c_cand, f_clean
                    else:
                        coarse_blobs, fine_blobs = [], all_blobs
                elif c_cand and not f_cand:
                    coarse_blobs, fine_blobs = [], c_cand
                else:
                    coarse_blobs, fine_blobs = self._auto_split_coarse_fine(all_blobs)
            else:
                coarse_blobs, fine_blobs = self._auto_split_coarse_fine(all_blobs)
            # 当分出高亮饱和粗针时，屏蔽整个粗针区后按细针自身动态范围做二次补提，
            # 既防止过曝大刀片压暗真实细针，又绝不把粗针侧面反光补提为细针
            if coarse_blobs and fine_blobs:
                fine_only_mask = _mask_out_coarse_zone(interior_mask, coarse_blobs, max(4.0, est_pin_r * 0.9))
                c_min_a = min(b['area'] for b in coarse_blobs)
                f_med_a = float(np.median([b['area'] for b in fine_blobs]))
                f_max_a = max(f_med_a * 3.2, 0.72 * c_min_a)
                if user_coarse_min > area_min:
                    f_max_a = min(f_max_a, user_coarse_min - 1e-3)
                fine_2 = self._extract_tophat_blobs(
                    tophat, fine_only_mask, a_min=area_min, snr_k=max(3.2, snr_k),
                    max_aspect=3.2, min_delta=14.0, max_area=min(max_pin_area, max(area_min, f_max_a)),
                    rel_frac=0.38, reject_mask_border=True
                )
                if len(fine_2) >= len(fine_blobs) and len(fine_2) <= max(len(fine_blobs) * 3, len(fine_blobs) + 24):
                    f_tol = max(4.0, est_pin_r * 1.1)
                    a_low_2 = max(float(area_min), 0.42 * f_med_a) if f_med_a >= 8.0 else float(area_min)
                    f_pk_med = float(np.median([b['peak'] for b in fine_blobs]))
                    pk_low_2 = max(20.0, 0.50 * f_pk_med)
                    ex_pts = np.array([[b['cx'], b['cy']] for b in fine_blobs], dtype=np.float64)
                    added = 0
                    for nb in fine_2:
                        if nb['area'] < a_low_2 or nb['peak'] < pk_low_2 or nb['snr'] < 4.5:
                            continue
                        d_ex = float(np.min(np.hypot(ex_pts[:, 0] - nb['cx'], ex_pts[:, 1] - nb['cy'])))
                        if d_ex > f_tol:
                            fine_blobs.append(nb)
                            added += 1
                    if added > 0 and len(fine_blobs) > len(ex_pts) * 3.0:
                        fine_blobs = fine_blobs[:len(ex_pts)]
            auto_split_used = True

        if not fine_blobs:
            raise ValueError(f"腔内未提取到有效细针 Pin（通道={pin_ch}，细针最小面积={int(round(area_min))}）")

        # 记录整体腔体参考中心（原图坐标系）：有粗针用粗针质心，否则用腔体中心
        def _rect_blob_to_orig(b):
            ox_c, oy_c = self._apply_affine_pts(M_to_orig, [[b['cx'], b['cy']]])[0]
            bw, bh = b['box'][2], b['box'][3]
            return {
                'cx': float(ox_c),
                'cy': float(oy_c),
                'box': (int(round(ox_c - bw * 0.5)), int(round(oy_c - bh * 0.5)), int(bw), int(bh)),
                'area': float(b['area']),
                'snr': float(b['snr']),
                'peak': float(b['peak']),
                'aspect': float(b['aspect']),
                'roundness': float(b['roundness']),
            }

        coarse_orig = [_rect_blob_to_orig(b) for b in coarse_blobs]
        fine_orig = [_rect_blob_to_orig(b) for b in fine_blobs]

        if coarse_orig:
            ref_cx = float(np.mean([c['cx'] for c in coarse_orig]))
            ref_cy = float(np.mean([c['cy'] for c in coarse_orig]))
        else:
            ref_cx = float(cav_pose['cx'])
            ref_cy = float(cav_pose['cy'])
        ref_center = (ref_cx, ref_cy)

        # 按行列顺序整理粗针 M1..Mk
        if coarse_orig:
            row_bucket_h = max(6.0, float(np.median([x['box'][3] for x in coarse_orig])) * 0.8)
            coarse_orig.sort(key=lambda c: (round(c['cy'] / row_bucket_h), c['cx']))
        coarse_pins = []
        for idx, c in enumerate(coarse_orig, start=1):
            coarse_pins.append({
                'label': f'M{idx}',
                'vec': (float(c['cx'] - ref_cx), float(c['cy'] - ref_cy)),
                'size': (int(c['box'][2]), int(c['box'][3])),
                'area': float(c['area']),
                'snr': float(c['snr']),
                'peak': float(c['peak']),
                'aspect': float(c['aspect']),
            })

        # 在原图坐标系拟合正交行列标准网格（直接复用 pin_grid 的非等距网格拟合与拖拽编辑器）
        grid = self._fit_pin_grid(fine_orig, coarse_orig, ref_center)
        # 将每颗细针的健康基线（area/snr/peak/aspect）挂到对应 cell 上
        if fine_orig and grid.get('cells'):
            th_g = float(grid['angle_rad'])
            ca, sa = float(np.cos(th_g)), float(np.sin(th_g))
            f_pts = np.array([[f['cx'], f['cy']] for f in fine_orig], dtype=np.float64)
            for cell in grid['cells']:
                u = float(grid['col_coords'][int(cell['c'])]) + float(cell.get('du', 0.0))
                v = float(grid['row_coords'][int(cell['r'])]) + float(cell.get('dv', 0.0))
                wx = ref_cx + ca * u - sa * v
                wy = ref_cy + sa * u + ca * v
                di = int(np.argmin(np.hypot(f_pts[:, 0] - wx, f_pts[:, 1] - wy)))
                fo = fine_orig[di]
                cell['area'] = float(fo['area'])
                cell['snr'] = float(fo['snr'])
                cell['peak'] = float(fo['peak'])
                cell['aspect'] = float(fo['aspect'])

        c_areas = [c['area'] for c in coarse_orig]
        f_areas = [f['area'] for f in fine_orig]
        coarse_area_stats = {
            'min': float(min(c_areas)) if c_areas else 0.0,
            'med': float(np.median(c_areas)) if c_areas else 0.0,
            'max': float(max(c_areas)) if c_areas else 0.0,
            'fine_max': float(max(f_areas)) if f_areas else 0.0,
            'fine_med': float(np.median(f_areas)) if f_areas else 1.0,
        }

        # 全图外扩 ROI 仅用于向后兼容显示；检测页支持 0 ROI 自动全图找腔
        cbx, cby, cbw, cbh = cav_pose['box']
        pad_roi = max(16, int(round(0.25 * max(cbw, cbh))))
        ux1 = max(0, cbx - pad_roi)
        uy1 = max(0, cby - pad_roi)
        ux2 = min(w_img, cbx + cbw + pad_roi)
        uy2 = min(h_img, cby + cbh + pad_roi)
        union_roi = (ux1, uy1, max(1, ux2 - ux1), max(1, uy2 - uy1))

        tmpl_params['channel_mode'] = channel_mode
        tmpl_params['pin_health_check'] = bool(tmpl_params.get('pin_health_check', True))
        tmpl_params['tophat_snr_k'] = float(snr_k)
        tmpl_params['max_angle_deg'] = float(max_angle_deg)

        tmpl_data = {
            'params': tmpl_params,
            'ref_frame_center': ref_center,
            'metal_box': cav_pose['box'],
            'user_frame_boxes': [union_roi],
            'coarse_region_boxes': list(clipped_frames),
            'fine_region_boxes': list(clipped_pins),
            'coarse_pins': coarse_pins,
            'coarse_area_stats': coarse_area_stats,
            'grid': grid,
            'pin_vectors': [],
            'shell_channel': shell_ch,
            'pin_channel': pin_ch,
            'est_pin_radius': float(est_pin_r),
            'auto_split_coarse': bool(auto_split_used and bool(coarse_pins)),
            'cavity_pose': {
                'cx': float(cav_pose['cx']),
                'cy': float(cav_pose['cy']),
                'w': float(cav_w),
                'h': float(cav_h),
                'angle_deg': float(cav_pose['angle_deg']),
                'quad': cav_pose['quad'],
                'box': cav_pose['box'],
                'pad': int(pad),
                'wall_margin': int(wall_margin),
                'rect_w': int(rw),
                'rect_h': int(rh),
                'M_to_rect': M_to_rect.tolist(),
                'M_to_orig': M_to_orig.tolist(),
                'inlier_ratio': float(cav_pose.get('inlier_ratio', 1.0)),
            },
        }
        preview = {
            'metal_box': cav_pose['box'],
            'cavity_quad': cav_pose['quad'],
            'is_pin_grid': True,
            'is_auto_cavity': True,
            'pins': [],
            'dashed_lines': [],
            'coarse_pins': [],
            'row_lines': [],
            'col_lines': [],
            'coarse_axes': [],
            'grid_box': None,
        }
        self.rebuild_grid_template(tmpl_data, preview_res=preview)
        logger.info(
            f"自动找腔模板生成成功: 腔体={cav_w:.1f}×{cav_h:.1f}px θ={cav_pose['angle_deg']:+.2f}° "
            f"(shell={shell_ch}, pin={pin_ch}) | 粗针={len(coarse_pins)} 细针={len(tmpl_data['pin_vectors'])}"
        )
        return {'data': tmpl_data, 'preview': preview}

    def _detect_single_auto_cavity(self, img, roi_box, tmpl_id, tmpl_data, dist_thresh, pixel_size):
        """
        单腔全自动检测（纯代码算法升级版）：
        - 自动分通道（自适应任意色温/偏色/单色/灰度，不硬编码青色）
        - 圆形暗角屏蔽 + 闭合亮铝框内暗腔自动寻址（免画待测区、自动踢掉半截残缺邻腔）
        - 1D 梯度峰值卡尺 + RANSAC 正交四边亚像素拟合 + 旋正裁切（仅小角度 ±15°，无 180° 翻转）
        - 形态学白顶帽局部对比度提针 + 逐针小窗自适应 MAD 阈值 + 软权重亚像素质心
        - 多数内点联合刚体 Kabsch 精对齐（无单侧杠杆放大）
        - **仅判定 Pin 针**（偏位 / 缺针 / 可选暗弱疑弯 / 面积异常）；外壳相对针群偏移仅作参考显示，绝不误报 NG！
        """
        h_img, w_img = img.shape[:2]
        cav_tpl = tmpl_data.get('cavity_pose')
        if not cav_tpl:
            return {
                'type': 'cavity_fail',
                'box': roi_box if roi_box[2] > 0 and roi_box[3] > 0 else (0, 0, w_img, h_img),
                'msg': f'模板{tmpl_id}无腔体数据(请以「自动找腔」模式重新生成)',
            }

        params = tmpl_data.get('params') or {}
        channel_mode = str(params.get('channel_mode', 'auto')).lower()
        max_angle_deg = float(params.get('max_angle_deg', 15.0))
        area_min = max(1.0, float(params.get('area_min', 1)))
        user_coarse_min = max(0.0, float(params.get('coarse_area_min', 0) or 0))
        snr_k = float(params.get('tophat_snr_k', 3.6))
        health_on = bool(params.get('pin_health_check', True))
        snr_min_ratio = float(params.get('snr_min_ratio', 0.42))
        area_min_ratio = float(params.get('area_min_ratio', 0.38))
        area_max_ratio = float(params.get('area_max_ratio', 2.25))

        # 若用户未画小框（或传入全图框），全图自动搜索；若画了局部框，优先在框内搜索，失败再回退全图
        rx, ry, rw_c, rh_c = roi_box
        is_full_roi = (rw_c <= 0 or rh_c <= 0 or (rw_c >= w_img - 4 and rh_c >= h_img - 4))
        raw_cav = None
        if not is_full_roi:
            raw_cav = self.find_complete_cavity(
                img, tmpl_cavity=cav_tpl, channel_mode=channel_mode,
                max_angle_deg=max_angle_deg, roi_hint=(rx, ry, rw_c, rh_c)
            )
        if raw_cav is None:
            raw_cav = self.find_complete_cavity(
                img, tmpl_cavity=cav_tpl, channel_mode=channel_mode,
                max_angle_deg=max_angle_deg, roi_hint=None
            )
        if raw_cav is None:
            return {
                'type': 'cavity_fail',
                'box': (rx, ry, rw_c, rh_c) if not is_full_roi else (4, 4, max(1, w_img - 8), max(1, h_img - 8)),
                'msg': f'未检测到完整腔体(T{tmpl_id})',
            }

        shell_gray, shell_ch = self.select_shell_gray(img, channel_mode=channel_mode)
        det_pose = self.fit_cavity_edges_caliper(shell_gray, raw_cav)

        tpl_w = float(cav_tpl['w'])
        tpl_h = float(cav_tpl['h'])
        pad = int(cav_tpl.get('pad', max(8, int(round(0.10 * min(tpl_w, tpl_h))))))
        wall_margin = int(cav_tpl.get('wall_margin', max(2, int(round(0.055 * min(tpl_w, tpl_h))))))
        rect_img, M_det_to_rect, M_det_to_orig = self._rectify_cavity(img, det_pose, tpl_w, tpl_h, pad)
        rh, rw = rect_img.shape[:2]

        # 构造当前腔体内缩掩膜（按实测宽/高防亮壁渗入）
        hw_in = max(4.0, 0.5 * det_pose['w'] - max(1.5, wall_margin * 0.7))
        hh_in = max(4.0, 0.5 * det_pose['h'] - max(1.5, wall_margin * 0.7))
        ix1 = max(0, int(np.floor(rw * 0.5 - hw_in)))
        iy1 = max(0, int(np.floor(rh * 0.5 - hh_in)))
        ix2 = min(rw, int(np.ceil(rw * 0.5 + hw_in)))
        iy2 = min(rh, int(np.ceil(rh * 0.5 + hh_in)))
        interior_mask = np.zeros((rh, rw), dtype=np.uint8)
        interior_mask[iy1:iy2, ix1:ix2] = 255
        interior_mask = self._exclude_wall_connected_tabs(rect_img, interior_mask, det_pose['w'], det_pose['h'])

        # 通道选择掩膜与建模完全一致（使用完整 wall_margin + 弹片屏蔽，避免亮铝壁弹片污染通道评分）
        cx1 = max(0, int(np.floor(rw * 0.5 - max(4.0, 0.5 * det_pose['w'] - wall_margin))))
        cy1 = max(0, int(np.floor(rh * 0.5 - max(4.0, 0.5 * det_pose['h'] - wall_margin))))
        cx2 = min(rw, int(np.ceil(rw * 0.5 + max(4.0, 0.5 * det_pose['w'] - wall_margin))))
        cy2 = min(rh, int(np.ceil(rh * 0.5 + max(4.0, 0.5 * det_pose['h'] - wall_margin))))
        ch_mask = np.zeros((rh, rw), dtype=np.uint8)
        ch_mask[cy1:cy2, cx1:cx2] = 255
        ch_mask = cv2.bitwise_and(ch_mask, interior_mask)
        if not np.any(ch_mask):
            ch_mask = interior_mask
        pin_gray, pin_ch = self.select_pin_gray(
            rect_img, roi_mask=ch_mask, channel_mode=channel_mode,
            preferred_channel=tmpl_data.get('pin_channel')
        )
        est_pin_r = float(tmpl_data.get('est_pin_radius', max(2.0, min(80.0, min(tpl_w, tpl_h) * 0.032))))
        tophat = self.compute_tophat(pin_gray, pin_radius_px=est_pin_r)

        in_vals = tophat[interior_mask > 0]
        if in_vals.size > 150000:
            in_vals = in_vals[::max(1, in_vals.size // 150000)]
        in_vals = in_vals.astype(np.float64)
        g_bg = float(np.median(in_vals)) if in_vals.size > 0 else 0.0
        g_sigma = max(float(np.median(np.abs(in_vals - g_bg))) * 1.4826, 2.0) if in_vals.size > 0 else 2.5

        # 将模板 Pin 与粗针（含用户在调整模式中手动拖拽后的最新坐标！）映射到标准旋正腔体空间
        M_tpl_to_rect = np.asarray(cav_tpl['M_to_rect'], dtype=np.float64)
        ref_cx, ref_cy = float(tmpl_data['ref_frame_center'][0]), float(tmpl_data['ref_frame_center'][1])
        grid = tmpl_data.get('grid') or {}
        cells = grid.get('cells') or []
        fine_vecs = tmpl_data.get('pin_vectors') or []
        coarse_tpl = tmpl_data.get('coarse_pins') or []

        all_tpl_meta = []
        fine_orig_pts = []
        for idx, pv in enumerate(fine_vecs):
            ox_p = ref_cx + float(pv['vec'][0])
            oy_p = ref_cy + float(pv['vec'][1])
            fine_orig_pts.append([ox_p, oy_p])
            cm = cells[idx] if idx < len(cells) else {}
            all_tpl_meta.append({
                'kind': 'fine',
                'idx': idx,
                'label': pv.get('label') or cm.get('label') or f'P{idx + 1}',
                'size': tuple(pv['size']),
                'area': float(cm.get('area', max(1.0, pv['size'][0] * pv['size'][1] * 0.7))),
                'snr': float(cm.get('snr', 0.0)),
                'peak': float(cm.get('peak', 80.0)),
                'aspect': float(cm.get('aspect', 1.2)),
            })
        coarse_orig_pts = []
        for idx, cp in enumerate(coarse_tpl):
            ox_p = ref_cx + float(cp['vec'][0])
            oy_p = ref_cy + float(cp['vec'][1])
            coarse_orig_pts.append([ox_p, oy_p])
            all_tpl_meta.append({
                'kind': 'coarse',
                'idx': idx,
                'label': cp.get('label', f'M{idx + 1}'),
                'size': tuple(cp['size']),
                'area': float(cp.get('area', max(4.0, cp['size'][0] * cp['size'][1] * 0.75))),
                'snr': float(cp.get('snr', 0.0)),
                'peak': float(cp.get('peak', 100.0)),
                'aspect': float(cp.get('aspect', 1.3)),
            })

        n_fine = len(fine_orig_pts)
        n_coarse = len(coarse_orig_pts)
        all_orig_arr = np.array(fine_orig_pts + coarse_orig_pts, dtype=np.float64).reshape(-1, 2)
        all_tpl_rect = self._apply_affine_pts(M_tpl_to_rect, all_orig_arr)
        fine_tpl_rect = all_tpl_rect[:n_fine]
        coarse_tpl_rect = all_tpl_rect[n_fine:]

        min_pitch = self._nearest_pitch(all_tpl_rect, fallback=max(8.0, min(tpl_w, tpl_h) * 0.12))
        max_pin_area = max(60.0, 0.055 * tpl_w * tpl_h)
        cand_blobs = self._extract_tophat_blobs(
            tophat, interior_mask, a_min=max(1.0, area_min * 0.6),
            snr_k=max(2.6, snr_k - 0.5), max_aspect=4.0, min_delta=8.0,
            max_area=max_pin_area * 2.0, rel_frac=0.34, reject_mask_border=True
        )

        # 第 1 步粗对齐：在旋正腔体内比较「零偏移 / 粗针星座 / 2D平移投票」候选位姿，
        # 按全针总内点数择优（同票优先靠近零偏移），既防周期性网格串行/串列，又能稳稳追上铝壳相对针群的大偏位！
        cand_poses = [(np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64))]
        cand_pts_all = np.array([[b['cx'], b['cy']] for b in cand_blobs], dtype=np.float64).reshape(-1, 2)

        if n_coarse >= 3 and len(cand_blobs) >= 3:
            stats = tmpl_data.get('coarse_area_stats') or {}
            c_min = float(stats.get('min', 4.0))
            f_max = float(stats.get('fine_max', 0.0))
            if f_max > 0 and c_min > 1.45 * f_max:
                min_ca = max(1.0, 0.45 * c_min, 0.5 * (f_max + c_min))
            else:
                min_ca = max(1.0, 0.45 * c_min)
            if user_coarse_min > 0.0:
                min_ca = max(min_ca, user_coarse_min)
            c_cands = [b for b in cand_blobs if b['area'] >= min_ca]
            if len(c_cands) >= min(3, n_coarse):
                c_pts = np.array([[b['cx'], b['cy']] for b in c_cands], dtype=np.float64)
                c_pitch = self._nearest_pitch(coarse_tpl_rect, fallback=min_pitch)
                match_tol = max(3.5, min(14.0, c_pitch * 0.32))
                c_res = self._match_coarse_constellation(
                    coarse_tpl_rect, c_pts,
                    max_angle_deg=min(10.0, max_angle_deg),
                    match_tol_px=match_tol,
                    coarse_trim_tol_px=max(1.8, dist_thresh / max(pixel_size, 1e-6) * 0.75),
                )
                if c_res is not None:
                    R_c, t_c = c_res['R'], c_res['t']
                    c_mean = np.mean(coarse_tpl_rect, axis=0)
                    c_pred_mean = (c_mean @ R_c.T) + t_c
                    if np.hypot(*(c_pred_mean - c_mean)) <= 0.28 * max(tpl_w, tpl_h):
                        cand_poses.append((R_c, t_c))

        if cand_pts_all.shape[0] > 0:
            dx0, dy0 = self._estimate_pin_shift_in_rect(
                all_tpl_rect, cand_pts_all,
                max_shift_px=max(10.0, 0.22 * max(tpl_w, tpl_h)),
                tol_px=max(2.0, min(6.0, min_pitch * 0.25)),
            )
            cand_poses.append((np.eye(2, dtype=np.float64), np.array([dx0, dy0], dtype=np.float64)))

        R_rect, t_rect = cand_poses[0]
        if cand_pts_all.shape[0] > 0 and all_tpl_rect.shape[0] > 0:
            eval_tol = max(3.0, min(0.42 * min_pitch, 10.0))
            tpl_center_m = np.mean(all_tpl_rect, axis=0)
            best_pose_key = None
            for R_p, t_p in cand_poses:
                pr = (all_tpl_rect @ R_p.T) + t_p
                dmin = np.min(np.hypot(pr[:, None, 0] - cand_pts_all[None, :, 0],
                                       pr[:, None, 1] - cand_pts_all[None, :, 1]), axis=1)
                inl_m = dmin <= eval_tol
                cnt = int(np.sum(inl_m))
                mean_d = float(np.mean(dmin[inl_m])) if cnt > 0 else eval_tol
                shift_mag = float(np.hypot(*(((tpl_center_m @ R_p.T) + t_p) - tpl_center_m)))
                key = (cnt, -round(mean_d, 2), -shift_mag)
                if best_pose_key is None or key > best_pose_key:
                    best_pose_key = key
                    R_rect, t_rect = R_p, t_p

        # 第 2 步精对齐：多数内点联合刚体 Kabsch 迭代（同时覆盖细针与粗针，消除单侧杠杆与单颗弯针拖拽）
        tol_px = float(dist_thresh) / max(float(pixel_size), 1e-6)
        win_r = max(4.5, min(0.46 * min_pitch, max(tol_px * 2.1, est_pin_r * 2.8, 7.5)))
        # 绝不超过半个最小节距，防止串到隔壁细针
        win_r = min(win_r, max(3.5, 0.48 * min_pitch))
        # 粗针尺寸更大且节距更宽：使用独立粗针搜索窗半径，避免粗针偏位时被细针小窗裁切造成质心截断误差
        if n_coarse >= 2:
            c_pitch_w = self._nearest_pitch(coarse_tpl_rect, fallback=min_pitch * 1.5)
            c_half_max = max(max(m['size']) * 0.5 for m in all_tpl_meta if m['kind'] == 'coarse')
            win_r_coarse = max(win_r, min(max(win_r, 0.50 * c_pitch_w), c_half_max + max(tol_px * 2.4, 8.0)))
        else:
            win_r_coarse = win_r

        max_iter = 3 if bool(params.get('grid_angle_refine', True)) else 1
        for it in range(max_iter):
            pred_rect = (all_tpl_rect @ R_rect.T) + t_rect
            src_m, dst_m = [], []
            for i in range(all_tpl_rect.shape[0]):
                is_c = (all_tpl_meta[i]['kind'] == 'coarse')
                wr_i = win_r_coarse if is_c else win_r
                m_ov = user_coarse_min if (is_c and user_coarse_min > 0.0) else 0.0
                m = self._measure_pin_in_window(
                    tophat, interior_mask, pred_rect[i, 0], pred_rect[i, 1],
                    win_r=wr_i, tpl_meta=all_tpl_meta[i], global_sigma=g_sigma,
                    snr_k=max(2.5, snr_k - 0.6), min_area_override=m_ov
                )
                if m is not None:
                    src_m.append(all_tpl_rect[i])
                    dst_m.append([m['cx'], m['cy']])
            if len(src_m) < 3:
                break
            src_a = np.asarray(src_m, dtype=np.float64)
            dst_a = np.asarray(dst_m, dtype=np.float64)
            # 先按当前残差做鲁棒 MAD 离群剔除（剔除弯针/偏位粗针）
            cur_pred = (src_a @ R_rect.T) + t_rect
            resids = np.hypot(dst_a[:, 0] - cur_pred[:, 0], dst_a[:, 1] - cur_pred[:, 1])
            med_r = float(np.median(resids))
            mad_r = float(np.median(np.abs(resids - med_r))) * 1.4826
            inl_thr = max(1.2, med_r + max(2.2 * mad_r, 0.8), min(tol_px * 0.85, 4.0) if it > 0 else win_r * 0.7)
            inl = resids <= inl_thr
            if int(np.sum(inl)) < max(3, int(0.5 * len(src_m))):
                keep_k = max(3, int(np.ceil(0.65 * len(src_m))))
                order_r = np.argsort(resids)[:keep_k]
                inl = np.zeros(len(src_m), dtype=bool)
                inl[order_r] = True
            R_new, t_new, ang_new, _ = self._fit_rigid_2d(src_a[inl], dst_a[inl])
            if abs(ang_new) > min(12.0, max_angle_deg):
                break
            if not bool(params.get('grid_angle_refine', True)):
                # 关闭精定角时仅微调平移
                delta_t = np.median(dst_a[inl] - (src_a[inl] @ R_rect.T), axis=0)
                t_rect = delta_t
            else:
                R_rect, t_rect = R_new, t_new

        # 第 3 步最终逐针精测与 4 维健康判定（仅判针！）
        # 先批量测量全部针以获得同帧中位峰值，用于“同帧归一化相对亮度”判定暗弱疑弯（抗整图光照衰减 -35%！）
        final_pred_rect = (all_tpl_rect @ R_rect.T) + t_rect
        raw_meas = []
        fine_peaks_cur, coarse_peaks_cur = [], []
        fine_peaks_tpl, coarse_peaks_tpl = [], []
        for i in range(all_tpl_rect.shape[0]):
            meta = all_tpl_meta[i]
            px_r, py_r = float(final_pred_rect[i, 0]), float(final_pred_rect[i, 1])
            is_c = (meta['kind'] == 'coarse')
            wr_i = win_r_coarse if is_c else win_r
            m_ov = user_coarse_min if (is_c and user_coarse_min > 0.0) else 0.0
            meas = self._measure_pin_in_window(
                tophat, interior_mask, px_r, py_r,
                win_r=wr_i, tpl_meta=meta, global_sigma=g_sigma,
                snr_k=max(2.2, snr_k - 0.9), min_area_override=m_ov
            )
            raw_meas.append(meas)
            tp = float(meta.get('peak', 0.0))
            if meta['kind'] == 'fine':
                if tp > 0:
                    fine_peaks_tpl.append(tp)
                if meas is not None:
                    fine_peaks_cur.append(meas['peak'])
            else:
                if tp > 0:
                    coarse_peaks_tpl.append(tp)
                if meas is not None:
                    coarse_peaks_cur.append(meas['peak'])

        f_med_cur = float(np.median(fine_peaks_cur)) if fine_peaks_cur else 0.0
        f_med_tpl = float(np.median(fine_peaks_tpl)) if fine_peaks_tpl else 0.0
        c_med_cur = float(np.median(coarse_peaks_cur)) if coarse_peaks_cur else 0.0
        c_med_tpl = float(np.median(coarse_peaks_tpl)) if coarse_peaks_tpl else 0.0

        fine_results = []
        coarse_results = []
        rect_pins_overlay = []
        rect_coarse_overlay = []

        # 统计细针 vs 粗针相对平移（纯参考，粗针本身已纳入联合网格逐颗判定）
        fine_res_vecs = []
        coarse_res_vecs = []

        for i in range(all_tpl_rect.shape[0]):
            meta = all_tpl_meta[i]
            px_r, py_r = float(final_pred_rect[i, 0]), float(final_pred_rect[i, 1])
            pw, ph = meta['size']
            pred_box_rect = (int(round(px_r - pw * 0.5)), int(round(py_r - ph * 0.5)), int(pw), int(ph))
            px_o, py_o = self._apply_affine_pts(M_det_to_orig, [[px_r, py_r]])[0]
            pred_box_orig = (int(round(px_o - pw * 0.5)), int(round(py_o - ph * 0.5)), int(pw), int(ph))

            meas = raw_meas[i]
            if meas is None:
                entry = {
                    'label': meta['label'],
                    'pred_box': pred_box_orig,
                    'actual_box': None,
                    'pred_center': (float(px_o), float(py_o)),
                    'actual_center': None,
                    'pred_center_rect': (px_r, py_r),
                    'actual_center_rect': None,
                    'dist': 9999.0,
                    'dx_um': 0.0,
                    'dy_um': 0.0,
                    'snr': 0.0,
                    'tpl_snr': float(meta['snr']),
                    'area_ratio': 0.0,
                    'status': 'lost',
                    'reason': '缺针',
                }
                r_entry = dict(entry, pred_box=pred_box_rect, actual_box=None)
            else:
                dx_r = meas['cx'] - px_r
                dy_r = meas['cy'] - py_r
                dist_px = float(np.hypot(dx_r, dy_r))
                dist_um = float(dist_px * pixel_size)
                ax_o, ay_o = self._apply_affine_pts(M_det_to_orig, [[meas['cx'], meas['cy']]])[0]
                abw, abh = meas['box'][2], meas['box'][3]
                actual_box_orig = (int(round(ax_o - abw * 0.5)), int(round(ay_o - abh * 0.5)), int(abw), int(abh))

                status = 'pass'
                reason = 'OK'
                if dist_um > dist_thresh:
                    status = 'fail'
                    reason = '偏位'
                elif health_on:
                    tpl_snr = float(meta.get('snr', 0.0))
                    tpl_area = float(meta.get('area', 0.0))
                    tpl_pk = float(meta.get('peak', 0.0))
                    med_cur = f_med_cur if meta['kind'] == 'fine' else c_med_cur
                    med_tpl = f_med_tpl if meta['kind'] == 'fine' else c_med_tpl
                    if med_cur > 10.0 and med_tpl > 10.0 and tpl_pk > 10.0:
                        rel_bright = (meas['peak'] / med_cur) / max(tpl_pk / med_tpl, 0.25)
                    else:
                        rel_bright = 1.0
                    # 同帧相对亮度骤降 -> 精准抓单颗轻度折弯变暗的针，同时完全免疫整图光源衰减/左右缓慢渐变
                    if tpl_snr >= 6.0 and rel_bright < snr_min_ratio:
                        status = 'weak'
                        reason = '暗弱疑弯'
                    elif tpl_area >= 12.0 and (meas['area_ratio'] < area_min_ratio or meas['area_ratio'] > area_max_ratio):
                        status = 'deform'
                        reason = '面积异常'

                if meta['kind'] == 'fine':
                    fine_res_vecs.append([dx_r, dy_r])
                else:
                    coarse_res_vecs.append([dx_r, dy_r])

                entry = {
                    'label': meta['label'],
                    'pred_box': pred_box_orig,
                    'actual_box': actual_box_orig,
                    'pred_center': (float(px_o), float(py_o)),
                    'actual_center': (float(ax_o), float(ay_o)),
                    'pred_center_rect': (px_r, py_r),
                    'actual_center_rect': (float(meas['cx']), float(meas['cy'])),
                    'dist': float(dist_um),
                    'dx_um': float(dx_r * pixel_size),
                    'dy_um': float(dy_r * pixel_size),
                    'snr': float(meas['snr']),
                    'tpl_snr': float(meta['snr']),
                    'area_ratio': float(meas['area_ratio']),
                    'status': status,
                    'reason': reason,
                }
                r_entry = dict(entry, pred_box=pred_box_rect, actual_box=meas['box'])

            if meta['kind'] == 'fine':
                fine_results.append(entry)
                rect_pins_overlay.append(r_entry)
            else:
                coarse_results.append(entry)
                rect_coarse_overlay.append(r_entry)

        # 构造从模板原图 -> 当前旋正图 -> 当前原图的组合刚体变换，投影网格行/列线与红 L 轴
        tpl_row_lines, tpl_col_lines, tpl_axes, _ = self._build_grid_geometry(
            grid, (ref_cx, ref_cy), coarse_tpl
        )

        def _map_pt_tpl_to_rect(pt):
            pr = self._apply_affine_pts(M_tpl_to_rect, [pt])[0]
            p_al = (pr @ R_rect.T) + t_rect
            return (float(p_al[0]), float(p_al[1]))

        def _map_pt_rect_to_orig(pt):
            po = self._apply_affine_pts(M_det_to_orig, [pt])[0]
            return (float(po[0]), float(po[1]))

        rect_row_lines, orig_row_lines = [], []
        for rl in tpl_row_lines:
            rp1, rp2 = _map_pt_tpl_to_rect(rl['p1']), _map_pt_tpl_to_rect(rl['p2'])
            rect_row_lines.append({'idx': rl['idx'], 'label': rl['label'], 'p1': rp1, 'p2': rp2})
            orig_row_lines.append({'idx': rl['idx'], 'label': rl['label'], 'p1': _map_pt_rect_to_orig(rp1), 'p2': _map_pt_rect_to_orig(rp2)})

        rect_col_lines, orig_col_lines = [], []
        for cl in tpl_col_lines:
            rp1, rp2 = _map_pt_tpl_to_rect(cl['p1']), _map_pt_tpl_to_rect(cl['p2'])
            rect_col_lines.append({'idx': cl['idx'], 'label': cl['label'], 'p1': rp1, 'p2': rp2})
            orig_col_lines.append({'idx': cl['idx'], 'label': cl['label'], 'p1': _map_pt_rect_to_orig(rp1), 'p2': _map_pt_rect_to_orig(rp2)})

        rect_axes, orig_axes = [], []
        for ax1, ax2 in tpl_axes:
            rp1, rp2 = _map_pt_tpl_to_rect(ax1), _map_pt_tpl_to_rect(ax2)
            rect_axes.append((rp1, rp2))
            orig_axes.append((_map_pt_rect_to_orig(rp1), _map_pt_rect_to_orig(rp2)))

        # 统计参考信息：外壳相对针群偏移（仅显示，绝不判 NG！）
        tpl_mean = np.mean(all_tpl_rect, axis=0)
        det_mean = (tpl_mean @ R_rect.T) + t_rect
        shell_shift_um = float(np.hypot(*(det_mean - tpl_mean)) * pixel_size)
        pin_rel_angle = float(np.degrees(np.arctan2(R_rect[1, 0], R_rect[0, 0])))
        total_angle_deg = float((det_pose['angle_deg'] - float(cav_tpl['angle_deg'])) + pin_rel_angle)

        group_shift_um = 0.0
        if fine_res_vecs and coarse_res_vecs:
            fm = np.median(np.asarray(fine_res_vecs, dtype=np.float64), axis=0)
            cm = np.median(np.asarray(coarse_res_vecs, dtype=np.float64), axis=0)
            group_shift_um = float(np.hypot(*(fm - cm)) * pixel_size)

        return {
            'type': 'product',
            'locate_mode': 'auto_cavity',
            'tmpl_id': tmpl_id,
            'frame_box': det_pose['box'],
            'cavity_quad': det_pose['quad'],
            'cavity_pose': det_pose,
            'angle_deg': total_angle_deg,
            'shell_angle_deg': float(det_pose['angle_deg']),
            'shell_shift_um': shell_shift_um,
            'shell_shift_fail': False,  # 工艺要求仅判针，外壳相对偏移绝不触发 NG
            'group_shift_um': group_shift_um,
            'group_shift_fail': False,  # 粗细针已在联合刚体网格下逐颗判定
            'shell_channel': shell_ch,
            'pin_channel': pin_ch,
            'caliper_inlier_ratio': float(det_pose.get('inlier_ratio', 1.0)),
            'coarse_pins': coarse_results,
            'pins': fine_results,
            'row_lines': orig_row_lines,
            'col_lines': orig_col_lines,
            'coarse_axes': orig_axes,
            # 旋正放大腔体视图与 NG 针特写专用数据（不写入 JSON）
            'rect_img': rect_img,
            'rect_tophat': tophat,
            'rect_overlay': {
                'pins': rect_pins_overlay,
                'coarse_pins': rect_coarse_overlay,
                'row_lines': rect_row_lines,
                'col_lines': rect_col_lines,
                'coarse_axes': rect_axes,
                'cavity_box': (pad, pad, int(round(tpl_w)), int(round(tpl_h))),
            },
        }

    @staticmethod
    def build_ng_pin_crop(src_img, pin_info, use_rect_coords=False, out_size=84):
        """
        为单颗 NG 针生成带标注的局部放大 BGR 特写图（绿十字=理论中心，红圆/箭头=实际质心）。
        """
        if src_img is None or src_img.size == 0 or not isinstance(pin_info, dict):
            return None
        bgr = cv2.cvtColor(src_img, cv2.COLOR_GRAY2BGR) if len(src_img.shape) == 2 else src_img
        h, w = bgr.shape[:2]
        pc = pin_info.get('pred_center_rect') if use_rect_coords else pin_info.get('pred_center')
        ac = pin_info.get('actual_center_rect') if use_rect_coords else pin_info.get('actual_center')
        pb = pin_info.get('pred_box')
        if pc is None and pb is not None:
            pc = (pb[0] + pb[2] * 0.5, pb[1] + pb[3] * 0.5)
        if ac is None and pin_info.get('actual_box') is not None:
            ab = pin_info['actual_box']
            ac = (ab[0] + ab[2] * 0.5, ab[1] + ab[3] * 0.5)
        if pc is None:
            return None

        pw = pb[2] if pb is not None else 8
        ph = pb[3] if pb is not None else 8
        dist_px = float(np.hypot(ac[0] - pc[0], ac[1] - pc[1])) if ac is not None else 0.0
        half = int(np.ceil(max(10.0, max(pw, ph) * 1.8, dist_px + 6.0)))

        cx, cy = float(pc[0]), float(pc[1])
        x1, y1 = int(np.floor(cx)) - half, int(np.floor(cy)) - half
        x2, y2 = x1 + 2 * half + 1, y1 + 2 * half + 1
        # 边界零填充保证理论中心始终居中
        crop = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)
        if sx2 > sx1 and sy2 > sy1:
            crop[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = bgr[sy1:sy2, sx1:sx2]

        ch_s, cw_s = crop.shape[:2]
        zoom = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        scale_x = out_size / max(float(cw_s), 1.0)
        scale_y = out_size / max(float(ch_s), 1.0)

        px_z = int(round((pc[0] - x1) * scale_x))
        py_z = int(round((pc[1] - y1) * scale_y))
        # 理论绿色十字
        cv2.line(zoom, (px_z - 9, py_z), (px_z + 9, py_z), (80, 255, 80), 1)
        cv2.line(zoom, (px_z, py_z - 9), (px_z, py_z + 9), (80, 255, 80), 1)
        if ac is not None:
            ax_z = int(round((ac[0] - x1) * scale_x))
            ay_z = int(round((ac[1] - y1) * scale_y))
            cv2.arrowedLine(zoom, (px_z, py_z), (ax_z, ay_z), (60, 80, 255), 2, tipLength=0.35)
            cv2.circle(zoom, (ax_z, ay_z), 3, (0, 220, 255), -1)
        else:
            cv2.circle(zoom, (px_z, py_z), 10, (60, 60, 255), 2)
        return zoom

    def _generate_single_template(self, img, frame_boxes, pin_boxes, params):
        h_img, w_img = img.shape[:2]
        tmpl_params = dict(params)
        edge_thresh = self.get_edge_thresh(tmpl_params)
        pin_min, pin_max = self.get_pin_thresh(tmpl_params)
        mode = self.get_locate_mode(tmpl_params)
        edge_min_len = tmpl_params.get('edge_min_len', 20)

        # 标准化存储拆分后的阈值键，同时保留 thresh_min/thresh_max 兼容旧版本
        tmpl_params['edge_thresh'] = int(round(edge_thresh))
        tmpl_params['pin_thresh_min'] = int(round(pin_min))
        tmpl_params['pin_thresh_max'] = int(round(pin_max))
        tmpl_params['thresh_min'] = int(round(pin_min))
        tmpl_params['thresh_max'] = int(round(pin_max))
        tmpl_params['locate_mode'] = mode

        clipped_frames = []
        for box in (frame_boxes or []):
            fx, fy, fw, fh = self._clip_box(box, w_img, h_img)
            if fw >= 5 and fh >= 5:
                clipped_frames.append((fx, fy, fw, fh))

        if mode == 'pin_grid':
            return self._generate_pin_grid_template(img, clipped_frames, pin_boxes, tmpl_params, pin_min, pin_max)

        if mode == 'auto_cavity':
            return self._generate_auto_cavity_template(img, clipped_frames, pin_boxes, tmpl_params)

        if mode == 'mark_only':
            # 纯 Mark 模式不依赖暗壳体找边；即使未画基准框也可直接根据 Pin 框自动生成参考框
            if clipped_frames:
                min_xf = float(min(b[0] for b in clipped_frames))
                min_yf = float(min(b[1] for b in clipped_frames))
                max_xf = float(max(b[0] + b[2] for b in clipped_frames))
                max_yf = float(max(b[1] + b[3] for b in clipped_frames))
            else:
                clipped_pins = [
                    self._clip_box(b, w_img, h_img) for b in (pin_boxes or [])
                ]
                clipped_pins = [b for b in clipped_pins if b[2] >= 1 and b[3] >= 1]
                if not clipped_pins:
                    raise ValueError("纯Mark模式下请至少绘制一个 Pin 区框")
                pad = 16
                x1 = max(0, min(b[0] for b in clipped_pins) - pad)
                y1 = max(0, min(b[1] for b in clipped_pins) - pad)
                x2 = min(w_img, max(b[0] + b[2] for b in clipped_pins) + pad)
                y2 = min(h_img, max(b[1] + b[3] for b in clipped_pins) + pad)
                clipped_frames = [(x1, y1, max(1, x2 - x1), max(1, y2 - y1))]
                min_xf, min_yf, max_xf, max_yf = float(x1), float(y1), float(x2), float(y2)
        else:
            found_frames = []
            for fx, fy, fw, fh in clipped_frames:
                if fw < 10 or fh < 10:
                    continue
                roi = img[fy:fy + fh, fx:fx + fw]
                edge_info = self._find_edges_scanline_subpixel(roi, edge_thresh, edge_min_len)
                if edge_info:
                    flx, fty, frx, fby, _ = edge_info
                    found_frames.append((fx + flx, fy + fty, fx + frx, fy + fby))
            if not found_frames:
                raise ValueError(
                    f"某模板未找到基准边（请检查 找边阈值={int(round(edge_thresh))} "
                    f"或 找边最小连续限制={int(edge_min_len)}px，或切换为「纯Mark定位」模式）"
                )
            min_xf = min(f[0] for f in found_frames)
            min_yf = min(f[1] for f in found_frames)
            max_xf = max(f[2] for f in found_frames)
            max_yf = max(f[3] for f in found_frames)

        # 保留浮点亚像素基准中心，避免 int 截断引入系统偏差
        ref_center = ((min_xf + max_xf) / 2.0, (min_yf + max_yf) / 2.0)

        min_x = int(round(min_xf))
        min_y = int(round(min_yf))
        max_x = int(round(max_xf))
        max_y = int(round(max_yf))

        found_pins = []
        pin_centroids = []
        for box in pin_boxes:
            px, py, pw, ph = self._clip_box(box, w_img, h_img)
            if pw < 1 or ph < 1:
                continue
            cands = self._find_pins_with_centroids(
                img[py:py + ph, px:px + pw],
                pin_min,
                pin_max,
                tmpl_params['area_min'],
            )
            for item in cands:
                bx, by, bw, bh = item['box']
                cx = px + item['cx']
                cy = py + item['cy']
                # 对重叠 Pin 框导致的重复候选去重（中心距 < 3px 视为同一 Pin）
                if any(np.hypot(cx - ox, cy - oy) < 3.0 for ox, oy in pin_centroids):
                    continue
                pin_centroids.append((cx, cy))
                found_pins.append((px + bx, py + by, bw, bh))

        vectors = []
        for (px, py, pw, ph), (cx, cy) in zip(found_pins, pin_centroids):
            vectors.append({
                "vec": (float(cx - ref_center[0]), float(cy - ref_center[1])),
                "size": (int(pw), int(ph)),
            })

        metal_box = (min_x, min_y, max(1, max_x - min_x), max(1, max_y - min_y))

        return {
            'data': {
                "ref_frame_center": ref_center,
                "pin_vectors": vectors,
                "params": tmpl_params,
                "metal_box": metal_box,
                "user_frame_boxes": clipped_frames,
            },
            'preview': {
                'dashed_lines': [(min_x, 0, min_x, h_img), (max_x, 0, max_x, h_img), (0, min_y, w_img, min_y), (0, max_y, w_img, max_y)],
                'ref_center': ref_center,
                'pins': found_pins,
                'metal_box': metal_box,
            }
        }

    def _get_mark_gray(self, mark):
        tpl = mark.get('img_cv2')
        if tpl is None and mark.get('img_b64'):
            tpl = self._decode_img(mark['img_b64'])
            if tpl is not None:
                mark['img_cv2'] = tpl
        if tpl is None or tpl.size == 0:
            return None
        if len(tpl.shape) == 3:
            return cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        return tpl

    @staticmethod
    def _refine_peak_subpixel(res, px, py):
        """对 matchTemplate 响应图的峰值做 1D 抛物线亚像素插值"""
        rh, rw = res.shape[:2]
        fx, fy = float(px), float(py)
        if 0 < px < rw - 1:
            vm, v0, vp = float(res[py, px - 1]), float(res[py, px]), float(res[py, px + 1])
            denom = vm - 2.0 * v0 + vp
            if abs(denom) > 1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (vm - vp) / denom))
                fx += delta
        if 0 < py < rh - 1:
            vm, v0, vp = float(res[py - 1, px]), float(res[py, px]), float(res[py + 1, px])
            denom = vm - 2.0 * v0 + vp
            if abs(denom) > 1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (vm - vp) / denom))
                fy += delta
        return fx, fy

    @staticmethod
    def _rotate_template(tpl_gray, angle_deg):
        th, tw = tpl_gray.shape[:2]
        center = ((tw - 1) / 2.0, (th - 1) / 2.0)
        rot_m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        return cv2.warpAffine(
            tpl_gray, rot_m, (tw, th),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

    def _build_search_windows(self, mx, my, tw, th, w_img, h_img, exp_ratio, min_score, allow_fallback, fallback_min_score):
        ew = int(round(tw * exp_ratio))
        eh = int(round(th * exp_ratio))
        if exp_ratio > 0:
            ew = max(1, ew)
            eh = max(1, eh)

        raw_stages = [
            ('local', max(0, mx - ew), max(0, my - eh), min(w_img, mx + tw + ew), min(h_img, my + th + eh), min_score)
        ]
        if allow_fallback:
            pad_mid = max(ew, eh, 150)
            pad_wide = max(ew * 2, eh * 2, 350)
            fb_score = max(min_score, fallback_min_score)
            raw_stages.extend([
                ('mid', max(0, mx - pad_mid), max(0, my - pad_mid), min(w_img, mx + tw + pad_mid), min(h_img, my + th + pad_mid), min_score),
                ('wide', max(0, mx - pad_wide), max(0, my - pad_wide), min(w_img, mx + tw + pad_wide), min(h_img, my + th + pad_wide), fb_score),
                ('global', 0, 0, w_img, h_img, fb_score),
            ])

        windows = []
        seen = set()
        for stage, sx, sy, ex, ey, req in raw_stages:
            key = (sx, sy, ex, ey)
            if key in seen:
                continue
            seen.add(key)
            windows.append((stage, sx, sy, ex, ey, req))
        return windows

    def _match_template_fast(self, roi, tpl_gray, use_pyramid=False):
        """对大图全图搜索启用 0.5x 粗定位 + 1.0x 精定位，其余直接原分辨率匹配"""
        rh, rw = roi.shape[:2]
        th, tw = tpl_gray.shape[:2]
        if use_pyramid and (rw * rh > 1600 * 1200) and tw >= 24 and th >= 24:
            roi_s = cv2.resize(roi, (rw // 2, rh // 2), interpolation=cv2.INTER_AREA)
            tpl_s = cv2.resize(tpl_gray, (tw // 2, th // 2), interpolation=cv2.INTER_AREA)
            if roi_s.shape[0] >= tpl_s.shape[0] and roi_s.shape[1] >= tpl_s.shape[1]:
                res_s = cv2.matchTemplate(roi_s, tpl_s, cv2.TM_CCOEFF_NORMED)
                _, max_s, _, loc_s = cv2.minMaxLoc(res_s)
                if np.isfinite(max_s):
                    pad = 24
                    rx1 = max(0, loc_s[0] * 2 - pad)
                    ry1 = max(0, loc_s[1] * 2 - pad)
                    rx2 = min(rw, loc_s[0] * 2 + tw + pad)
                    ry2 = min(rh, loc_s[1] * 2 + th + pad)
                    sub = roi[ry1:ry2, rx1:rx2]
                    if sub.shape[0] >= th and sub.shape[1] >= tw:
                        res = cv2.matchTemplate(sub, tpl_gray, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, max_loc = cv2.minMaxLoc(res)
                        if np.isfinite(max_val):
                            fx, fy = self._refine_peak_subpixel(res, max_loc[0], max_loc[1])
                            return float(max_val), rx1 + fx, ry1 + fy

        res = cv2.matchTemplate(roi, tpl_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if not np.isfinite(max_val):
            return -1.0, 0.0, 0.0
        fx, fy = self._refine_peak_subpixel(res, max_loc[0], max_loc[1])
        return float(max_val), fx, fy

    def _match_single_mark(
        self, img_gray, mark, exp_ratio,
        min_score=0.65, allow_fallback=False, fallback_min_score=0.72,
        allow_rotation_fallback=False
    ):
        h_img, w_img = img_gray.shape[:2]
        mx, my, _, _ = [int(round(v)) for v in mark['box']]
        tpl_gray = self._get_mark_gray(mark)
        if tpl_gray is None:
            return {'matched': False, 'score': 0.0, 'reason': 'Mark模板图像缺失或损坏'}

        th, tw = tpl_gray.shape[:2]
        if th > h_img or tw > w_img:
            return {'matched': False, 'score': 0.0, 'reason': 'Mark模板尺寸大于当前图像'}

        if float(np.std(tpl_gray)) < 1e-3:
            return {'matched': False, 'score': 0.0, 'reason': 'Mark区域对比度过低(纯色无特征)'}

        windows = self._build_search_windows(
            mx, my, tw, th, w_img, h_img,
            exp_ratio, min_score, allow_fallback, fallback_min_score
        )

        best_score = -1.0
        best_stage = 'local'

        # 阶段一：0° 模板匹配（由近及远逐级扩窗）
        for stage, sx, sy, ex, ey, req_score in windows:
            roi = img_gray[sy:ey, sx:ex]
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            max_val, fx, fy = self._match_template_fast(roi, tpl_gray, use_pyramid=(stage == 'global'))
            if max_val < 0:
                continue
            if max_val > best_score:
                best_score = max_val
                best_stage = stage
            if max_val >= req_score:
                match_x = sx + fx
                match_y = sy + fy
                return {
                    'matched': True,
                    'score': max_val,
                    'dx': match_x - mx,
                    'dy': match_y - my,
                    'tpl_box': (mx, my, tw, th),
                    'match_box': (match_x, match_y, tw, th),
                    'tpl_center': (mx + tw / 2.0, my + th / 2.0),
                    'cur_center': (match_x + tw / 2.0, match_y + th / 2.0),
                    'stage': stage,
                    'angle_hint': 0.0,
                }

        # 阶段二：仅在 0° 匹配全部失败且启用旋转兜底时，尝试小角度模板匹配
        if allow_rotation_fallback:
            angles = (-3.0, 3.0, -6.0, 6.0, -10.0, 10.0, -15.0, 15.0)
            rotated_tpls = [(ang, self._rotate_template(tpl_gray, ang)) for ang in angles]
            for stage, sx, sy, ex, ey, req_score in windows:
                roi = img_gray[sy:ey, sx:ex]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue
                stage_best = None
                use_pyr = (stage == 'global')
                for ang, rtpl in rotated_tpls:
                    max_val, fx, fy = self._match_template_fast(roi, rtpl, use_pyramid=use_pyr)
                    if max_val < 0:
                        continue
                    if max_val > best_score:
                        best_score = max_val
                        best_stage = f"{stage}({ang:+.0f}°)"
                    if max_val >= req_score and (stage_best is None or max_val > stage_best[0]):
                        stage_best = (max_val, ang, fx, fy)
                if stage_best is not None:
                    score, ang, fx, fy = stage_best
                    match_x = sx + fx
                    match_y = sy + fy
                    return {
                        'matched': True,
                        'score': score,
                        'dx': match_x - mx,
                        'dy': match_y - my,
                        'tpl_box': (mx, my, tw, th),
                        'match_box': (match_x, match_y, tw, th),
                        'tpl_center': (mx + tw / 2.0, my + th / 2.0),
                        'cur_center': (match_x + tw / 2.0, match_y + th / 2.0),
                        'stage': f"{stage}_rot",
                        # getRotationMatrix2D 正角度在图像坐标系为逆时针，工件顺时针偏移量为 -ang
                        'angle_hint': -ang,
                    }

        score_txt = f"{max(0.0, best_score):.2f}" if best_score >= 0 else "0.00"
        return {
            'matched': False,
            'score': max(0.0, best_score),
            'reason': f"最高相似度 {score_txt} < {min_score:.2f} (阶段:{best_stage})",
        }

    @staticmethod
    def _estimate_rigid_transform(src_pts, dst_pts):
        """计算从 src_pts（当前图）到 dst_pts（模板图）的 2D 刚体变换（纯平移+旋转，无缩放/剪切）

        返回 (M_2x3, dut_angle_deg, max_residual_px, tpl_span_px)
        """
        src = np.asarray(src_pts, dtype=np.float64)
        dst = np.asarray(dst_pts, dtype=np.float64)
        if len(src) == 1:
            tx = float(dst[0, 0] - src[0, 0])
            ty = float(dst[0, 1] - src[0, 1])
            M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
            return M, 0.0, 0.0, 0.0

        c_src = src.mean(axis=0)
        c_dst = dst.mean(axis=0)
        s0 = src - c_src
        d0 = dst - c_dst

        tpl_span = 0.0
        for i in range(len(dst)):
            for j in range(i + 1, len(dst)):
                dist = float(np.hypot(dst[j, 0] - dst[i, 0], dst[j, 1] - dst[i, 1]))
                if dist > tpl_span:
                    tpl_span = dist

        if tpl_span < 10.0:
            tx = float(c_dst[0] - c_src[0])
            ty = float(c_dst[1] - c_src[1])
            M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
            residuals = np.linalg.norm((src + np.array([tx, ty])) - dst, axis=1)
            return M, 0.0, float(np.max(residuals)), tpl_span

        a = float(np.sum(s0[:, 0] * d0[:, 0] + s0[:, 1] * d0[:, 1]))
        b = float(np.sum(s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0]))
        norm = float(np.hypot(a, b))
        if norm < 1e-9:
            c, s = 1.0, 0.0
        else:
            c, s = a / norm, b / norm

        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        t = c_dst - R @ c_src
        M = np.array([[c, -s, t[0]], [s, c, t[1]]], dtype=np.float32)

        transformed = (src @ R.T) + t
        residuals = np.linalg.norm(transformed - dst, axis=1)
        # warp 旋转角为 atan2(s, c)，工件相对模板的角度偏差为其相反数
        dut_angle_deg = float(-np.degrees(np.arctan2(s, c)))
        return M, dut_angle_deg, float(np.max(residuals)), tpl_span

    def match_marks(self, frame, exp_pct, min_score=0.65, allow_fallback=False):
        if not self.marks or frame is None:
            return False, (0, 0)

        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        exp_ratio = max(0.0, float(exp_pct)) / 100.0
        avg_dx, avg_dy = 0.0, 0.0

        for mark in self.marks:
            item = self._match_single_mark(
                img_gray, mark, exp_ratio,
                min_score=min_score,
                allow_fallback=allow_fallback,
            )
            if not item['matched']:
                return False, (0, 0)
            avg_dx += item['dx']
            avg_dy += item['dy']

        n = len(self.marks)
        return True, (int(round(avg_dx / n)), int(round(avg_dy / n)))

    def align_image_by_marks(self, frame, exp_pct, min_score=0.65, allow_fallback=True, max_angle_deg=25.0):
        """基于 Mark 点对图像执行刚体对齐（1个Mark平移；2-3个Mark平移+旋转），返回 (aligned_img, info)"""
        if frame is None:
            return frame, {'status': 'failed', 'matched': False, 'message': '图像为空', 'details': []}
        if not self.marks:
            return frame, {'status': 'no_marks', 'matched': False, 'message': '未配置Mark点', 'details': []}

        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        exp_ratio = max(0.0, float(exp_pct)) / 100.0
        details = []

        for idx, mark in enumerate(self.marks):
            item = self._match_single_mark(
                img_gray, mark, exp_ratio,
                min_score=min_score,
                allow_fallback=allow_fallback,
                allow_rotation_fallback=allow_fallback,
            )
            item['index'] = idx + 1
            details.append(item)
            if not item['matched']:
                msg = f"Mark#{idx + 1} 匹配失败: {item.get('reason', '未知原因')}"
                logger.warning(msg)
                return frame, {
                    'status': 'failed',
                    'matched': False,
                    'message': msg,
                    'details': details,
                }

        src_pts = [d['cur_center'] for d in details]
        dst_pts = [d['tpl_center'] for d in details]
        M, angle_deg, max_residual, tpl_span = self._estimate_rigid_transform(src_pts, dst_pts)

        if len(details) >= 2 and tpl_span >= 10.0:
            max_allowed_res = max(8.0, 0.025 * tpl_span)
            if max_residual > max_allowed_res:
                msg = f"Mark点几何间距不一致(误差 {max_residual:.1f}px > {max_allowed_res:.1f}px)，疑似误匹配"
                logger.warning(msg)
                return frame, {
                    'status': 'failed',
                    'matched': False,
                    'message': msg,
                    'details': details,
                }
            if abs(angle_deg) > max_angle_deg:
                msg = f"Mark点计算旋转角过大({angle_deg:+.1f}° > ±{max_angle_deg:.0f}°)，疑似误匹配"
                logger.warning(msg)
                return frame, {
                    'status': 'failed',
                    'matched': False,
                    'message': msg,
                    'details': details,
                }

        avg_dx = float(np.mean([d['dx'] for d in details]))
        avg_dy = float(np.mean([d['dy'] for d in details]))
        min_match_score = float(min(d['score'] for d in details))
        used_fallback = any(d['stage'] != 'local' for d in details)

        h_img, w_img = frame.shape[:2]
        aligned = cv2.warpAffine(
            frame, M, (w_img, h_img),
            flags=cv2.INTER_LINEAR,
            borderValue=(255, 255, 255),
        )

        msg = f"dx={avg_dx:+.1f}, dy={avg_dy:+.1f}"
        if len(details) >= 2 and tpl_span >= 10.0:
            msg += f", 角度={angle_deg:+.2f}°"
        elif details[0].get('angle_hint', 0.0) != 0.0:
            msg += f" (疑似偏斜约{details[0]['angle_hint']:+.0f}°，建议设2个Mark以纠偏角度)"
        msg += f", 相似度={min_match_score:.2f}"
        if used_fallback:
            msg += " [扩窗匹配]"

        logger.info(f"Mark点矫正成功: {msg}")
        return aligned, {
            'status': 'ok',
            'matched': True,
            'dx': avg_dx,
            'dy': avg_dy,
            'angle': angle_deg,
            'min_match_score': min_match_score,
            'max_residual': max_residual,
            'used_fallback': used_fallback,
            'matrix': M,
            'details': details,
            'message': msg,
        }

    @staticmethod
    def is_product_ok(res):
        """统一判断单个检测结果是否 OK（兼容 edge / mark_only / pin_grid）。"""
        if not isinstance(res, dict) or res.get('type') != 'product':
            return False
        if not all(p.get('status') == 'pass' for p in res.get('pins', [])):
            return False
        if res.get('coarse_pins') and not all(p.get('status') == 'pass' for p in res['coarse_pins']):
            return False
        if res.get('group_shift_fail'):
            return False
        return True

    def _detect_single_pin_grid(
        self, img, roi_box, tmpl_id, tmpl_data,
        pin_min, pin_max, dist_thresh, pixel_size, search_margin
    ):
        """
        单只连接器独立的「粗针Mark定位 + 标准行列网格检测」。
        支持测试页画整只连接器宽松框或仅画粗针宽松框；多只同型号连接器各自独立定位与旋正。
        """
        rx, ry, rw_c, rh_c = roi_box
        h_img, w_img = img.shape[:2]
        coarse_tpl = tmpl_data.get('coarse_pins') or []
        if not coarse_tpl:
            return {
                'type': 'coarse_fail',
                'box': (rx, ry, rw_c, rh_c),
                'msg': f'模板{tmpl_id}无粗针数据(请以粗针网格模式重新生成)',
            }

        params = tmpl_data.get('params') or {}
        area_min = max(1.0, float(params.get('area_min', 10)))
        user_coarse_min = max(0.0, float(params.get('coarse_area_min', 0) or 0))
        stats = tmpl_data.get('coarse_area_stats') or {}
        c_min = float(stats.get('min', max(1.0, user_coarse_min if user_coarse_min > 0 else area_min)))
        c_med = float(stats.get('med', c_min))
        c_max = float(stats.get('max', c_med))
        f_max = float(stats.get('fine_max', 0.0))

        # 面积区间过滤：当粗针明显大于细针或用户显式设置了粗针最小面积时，排除细针、粗针侧面反光与超大金属外框
        if f_max > 0 and c_min > 1.5 * f_max:
            min_c_area = max(area_min, min(0.45 * c_min, c_min - 1.0), 0.5 * (f_max + c_min))
        else:
            min_c_area = max(area_min, 0.45 * c_min)
        if user_coarse_min > 0.0:
            min_c_area = max(min_c_area, user_coarse_min)
        max_c_area = max(c_max * 2.8, c_med * 3.5, 25.0)

        roi_img = img[ry:ry + rh_c, rx:rx + rw_c]
        raw_cands = self._find_pins_with_centroids(roi_img, pin_min, pin_max, min_c_area)
        coarse_cands = []
        for c in raw_cands:
            if c['area'] > max_c_area:
                continue
            bx, by, bw, bh = c['box']
            coarse_cands.append({
                'box': (rx + bx, ry + by, bw, bh),
                'cx': rx + float(c['cx']),
                'cy': ry + float(c['cy']),
                'area': float(c['area']),
            })

        # 若 ROI 杂点过多，优先保留面积最接近模板粗针中位面积的前 K 个候选
        m_coarse = len(coarse_tpl)
        max_keep = max(32, m_coarse * 4)
        if len(coarse_cands) > max_keep:
            coarse_cands.sort(key=lambda c: abs(c['area'] - c_med))
            coarse_cands = coarse_cands[:max_keep]

        ref_cx, ref_cy = float(tmpl_data['ref_frame_center'][0]), float(tmpl_data['ref_frame_center'][1])
        tpl_coarse_xy = np.array(
            [[ref_cx + float(cp['vec'][0]), ref_cy + float(cp['vec'][1])] for cp in coarse_tpl],
            dtype=np.float64,
        )
        cand_xy = np.array([[c['cx'], c['cy']] for c in coarse_cands], dtype=np.float64) if coarse_cands else np.zeros((0, 2))

        dist_tol_px = float(dist_thresh) / max(float(pixel_size), 1e-6)
        match_tol_px = max(6.0, min(24.0, dist_tol_px * 1.5 + 4.0))
        trim_tol_px = max(1.8, dist_tol_px * 0.9)

        pose = self._match_coarse_constellation(
            tpl_coarse_xy, cand_xy,
            max_angle_deg=25.0,
            match_tol_px=match_tol_px,
            coarse_trim_tol_px=trim_tol_px,
        )
        min_req = 1 if m_coarse == 1 else max(2, int(np.ceil(m_coarse * 0.5)))
        if pose is None or len(pose['matches']) < min_req:
            logger.warning(f"模板 {tmpl_id} 在检测区粗针定位失败 (候选={len(coarse_cands)}, 需>={min_req})")
            return {
                'type': 'coarse_fail',
                'box': (rx, ry, rw_c, rh_c),
                'msg': '粗针Fail',
            }

        R_coarse = pose['R']
        t_coarse = pose['t']
        angle_deg = float(pose['angle_deg'])
        match_map = dict(pose['matches'])

        # 1. 粗针自身 OK/NG 校验（用已剔除异常粗针的刚体位姿评估每颗粗针）
        coarse_results = []
        matched_coarse_pts = []
        inlier_tpl_pts = []
        inlier_dst_pts = []
        inlier_set = set(a for a, _ in pose.get('inliers', pose['matches']))
        for idx_c, cp in enumerate(coarse_tpl):
            tx, ty = float(tpl_coarse_xy[idx_c, 0]), float(tpl_coarse_xy[idx_c, 1])
            pcx = float(R_coarse[0, 0] * tx + R_coarse[0, 1] * ty + t_coarse[0])
            pcy = float(R_coarse[1, 0] * tx + R_coarse[1, 1] * ty + t_coarse[1])
            cw, ch = int(max(1, cp['size'][0])), int(max(1, cp['size'][1]))
            pbox = (int(round(pcx - cw / 2.0)), int(round(pcy - ch / 2.0)), cw, ch)
            lbl = cp.get('label', f"M{idx_c + 1}")
            if idx_c in match_map:
                cand = coarse_cands[match_map[idx_c]]
                d_px = float(np.hypot(cand['cx'] - pcx, cand['cy'] - pcy))
                d_um = d_px * pixel_size
                matched_coarse_pts.append((cand['cx'], cand['cy']))
                if idx_c in inlier_set:
                    inlier_tpl_pts.append((tx, ty))
                    inlier_dst_pts.append((cand['cx'], cand['cy']))
                coarse_results.append({
                    'label': lbl,
                    'pred_box': pbox,
                    'actual_box': cand['box'],
                    'dist': d_um,
                    'status': 'pass' if d_um <= dist_thresh else 'fail',
                })
            else:
                coarse_results.append({
                    'label': lbl,
                    'pred_box': pbox,
                    'actual_box': None,
                    'dist': 0.0,
                    'status': 'fail',
                })

        # 2. 根据粗针位姿投影细针标准网格，在全图合并 ROI 内一次性提取细针候选
        pin_vectors = tmpl_data.get('pin_vectors', [])
        grid = tmpl_data.get('grid')
        tpl_fine_xy = np.array(
            [[ref_cx + float(v['vec'][0]), ref_cy + float(v['vec'][1])] for v in pin_vectors],
            dtype=np.float64,
        ) if pin_vectors else np.zeros((0, 2))

        def _extract_fine_cands(R_use, t_use, extra_pad):
            if len(tpl_fine_xy) == 0:
                return []
            proj = (tpl_fine_xy @ R_use.T) + t_use
            ws = [float(v['size'][0]) for v in pin_vectors]
            hs = [float(v['size'][1]) for v in pin_vectors]
            ux1 = max(0, int(np.floor(np.min(proj[:, 0] - np.array(ws) / 2.0) - extra_pad)))
            uy1 = max(0, int(np.floor(np.min(proj[:, 1] - np.array(hs) / 2.0) - extra_pad)))
            ux2 = min(w_img, int(np.ceil(np.max(proj[:, 0] + np.array(ws) / 2.0) + extra_pad)))
            uy2 = min(h_img, int(np.ceil(np.max(proj[:, 1] + np.array(hs) / 2.0) + extra_pad)))
            if ux2 <= ux1 or uy2 <= uy1:
                return []
            local = self._find_pins_with_centroids(img[uy1:uy2, ux1:ux2], pin_min, pin_max, area_min)
            out = []
            for c in local:
                bx, by, bw, bh = c['box']
                gx = ux1 + float(c['cx'])
                gy = uy1 + float(c['cy'])
                # 排除已匹配的粗针
                if any(np.hypot(gx - mx, gy - my) < 3.0 for mx, my in matched_coarse_pts):
                    continue
                out.append({
                    'box': (ux1 + bx, uy1 + by, bw, bh),
                    'cx': gx,
                    'cy': gy,
                    'area': float(c['area']),
                })
            return out

        def _pair_fine(R_use, t_use, cands, sr):
            if len(tpl_fine_xy) == 0 or not cands:
                return {}
            proj = (tpl_fine_xy @ R_use.T) + t_use
            pairs = []
            for p_idx, v in enumerate(pin_vectors):
                wt, ht = float(v['size'][0]), float(v['size'][1])
                pcx, pcy = float(proj[p_idx, 0]), float(proj[p_idx, 1])
                max_a = max(200.0, 8.0 * wt * ht)
                if f_max > 0 and c_min > 1.8 * f_max:
                    max_a = min(max_a, max(f_max * 3.5, 0.5 * (f_max + c_min)))
                hw = wt / 2.0 + sr
                hh = ht / 2.0 + sr
                for c_idx, cand in enumerate(cands):
                    if cand['area'] > max_a:
                        continue
                    dx_p = cand['cx'] - pcx
                    dy_p = cand['cy'] - pcy
                    if abs(dx_p) <= hw and abs(dy_p) <= hh:
                        pairs.append((float(np.hypot(dx_p, dy_p)), p_idx, c_idx))
            pairs.sort(key=lambda it: it[0])
            used_p, used_c = set(), set()
            assigned = {}
            for d_px, p_idx, c_idx in pairs:
                if p_idx in used_p or c_idx in used_c:
                    continue
                used_p.add(p_idx)
                used_c.add(c_idx)
                assigned[p_idx] = (c_idx, d_px)
            return assigned

        # 估计最小网格节距，避免丢针时误吸附到太远的杂点
        min_pitch = 999.0
        if isinstance(grid, dict):
            rc = sorted(float(x) for x in grid.get('row_coords', []))
            cc = sorted(float(x) for x in grid.get('col_coords', []))
            for arr in (rc, cc):
                for i in range(len(arr) - 1):
                    d = arr[i + 1] - arr[i]
                    if d > 2.0:
                        min_pitch = min(min_pitch, d)
        if min_pitch < 900.0:
            fine_sr = max(dist_tol_px + 4.0, min(float(search_margin), 0.80 * min_pitch))
        else:
            fine_sr = float(search_margin)

        fine_cands = _extract_fine_cands(R_coarse, t_coarse, extra_pad=fine_sr + 12.0)

        # 3. 可选：粗针锚定 + 多数细针内点鲁棒精定角（消除单侧粗针杠杆放大），并复核针组整体偏移
        R_use, t_use = R_coarse, t_coarse
        group_shift_um = 0.0
        group_shift_fail = False
        use_refine = bool(params.get('grid_angle_refine', True))

        if use_refine and len(tpl_fine_xy) >= 4 and len(fine_cands) >= 4:
            for _ in range(2):
                assigned_tmp = _pair_fine(R_use, t_use, fine_cands, fine_sr)
                if len(assigned_tmp) < max(4, int(np.ceil(len(tpl_fine_xy) * 0.5))):
                    break
                f_dists = np.array([d for _, d in assigned_tmp.values()], dtype=np.float64)
                med_d = float(np.median(f_dists))
                mad_d = float(np.median(np.abs(f_dists - med_d)))
                inl_thr = max(1.5, min(fine_sr, med_d + 2.5 * max(mad_d, 0.3)))
                src_all = list(inlier_tpl_pts)
                dst_all = list(inlier_dst_pts)
                fine_inliers_src = []
                fine_inliers_dst = []
                for p_idx, (c_idx, d_px) in assigned_tmp.items():
                    if d_px <= inl_thr:
                        sp = (float(tpl_fine_xy[p_idx, 0]), float(tpl_fine_xy[p_idx, 1]))
                        dp = (fine_cands[c_idx]['cx'], fine_cands[c_idx]['cy'])
                        src_all.append(sp)
                        dst_all.append(dp)
                        fine_inliers_src.append(sp)
                        fine_inliers_dst.append(dp)
                if len(fine_inliers_src) >= max(4, int(np.ceil(len(tpl_fine_xy) * 0.5))):
                    R_new, t_new, ang_new, _ = self._fit_rigid_2d(src_all, dst_all)
                    d_ang = ((ang_new - angle_deg + 180.0) % 360.0) - 180.0
                    if abs(d_ang) <= 6.0:
                        R_use, t_use = R_new, t_new
                        angle_deg = float(ang_new)

            # 复核：细针内点群体中心 vs 粗针内点群体中心 是否整体相对移位
            if inlier_tpl_pts:
                assigned_chk = _pair_fine(R_use, t_use, fine_cands, fine_sr)
                f_dists = np.array([d for _, d in assigned_chk.values()], dtype=np.float64) if assigned_chk else np.array([])
                if len(f_dists) >= 4:
                    med_d = float(np.median(f_dists))
                    mad_d = float(np.median(np.abs(f_dists - med_d)))
                    inl_thr = max(1.5, med_d + 2.5 * max(mad_d, 0.3))
                    f_src = [tpl_fine_xy[p_idx] for p_idx, (_, d_px) in assigned_chk.items() if d_px <= inl_thr]
                    f_dst = [[fine_cands[c_idx]['cx'], fine_cands[c_idx]['cy']] for p_idx, (c_idx, d_px) in assigned_chk.items() if d_px <= inl_thr]
                    if len(f_src) >= 4:
                        c_tpl_mean = np.mean(np.asarray(inlier_tpl_pts, dtype=np.float64), axis=0)
                        c_dst_mean = np.mean(np.asarray(inlier_dst_pts, dtype=np.float64), axis=0)
                        f_tpl_mean = np.mean(np.asarray(f_src, dtype=np.float64), axis=0)
                        f_dst_mean = np.mean(np.asarray(f_dst, dtype=np.float64), axis=0)
                        expected_rel = R_use @ (f_tpl_mean - c_tpl_mean)
                        actual_rel = f_dst_mean - c_dst_mean
                        group_shift_px = float(np.linalg.norm(actual_rel - expected_rel))
                        group_shift_um = group_shift_px * pixel_size
                        if group_shift_um > dist_thresh:
                            group_shift_fail = True

        # 4. 最终细针 1 对 1 评估
        final_assigned = _pair_fine(R_use, t_use, fine_cands, fine_sr)
        proj_final = (tpl_fine_xy @ R_use.T) + t_use if len(tpl_fine_xy) > 0 else np.zeros((0, 2))
        pin_results = []
        for p_idx, v in enumerate(pin_vectors):
            wt, ht = int(max(1, v['size'][0])), int(max(1, v['size'][1]))
            pcx, pcy = float(proj_final[p_idx, 0]), float(proj_final[p_idx, 1])
            pbox = (int(round(pcx - wt / 2.0)), int(round(pcy - ht / 2.0)), wt, ht)
            lbl = v.get('label', f"P{p_idx + 1}")
            if p_idx in final_assigned:
                c_idx, d_px = final_assigned[p_idx]
                cand = fine_cands[c_idx]
                d_um = d_px * pixel_size
                pin_results.append({
                    'label': lbl,
                    'pred_box': pbox,
                    'actual_box': cand['box'],
                    'dist': d_um,
                    'status': 'pass' if d_um <= dist_thresh else 'fail',
                })
            else:
                pin_results.append({
                    'label': lbl,
                    'pred_box': pbox,
                    'actual_box': None,
                    'dist': 0.0,
                    'status': 'fail',
                })

        # 5. 生成投影后的网格线与参考 L 轴（用于画布与存档图可视化）
        row_lines, col_lines, axes = [], [], []
        if isinstance(grid, dict):
            row_lines, col_lines, axes, _ = self._build_grid_geometry(
                grid, (ref_cx, ref_cy), coarse_tpl, R=R_use, t=t_use
            )

        all_boxes = [p['pred_box'] for p in coarse_results] + [p['pred_box'] for p in pin_results]
        if all_boxes:
            fx1 = min(b[0] for b in all_boxes) - 6
            fy1 = min(b[1] for b in all_boxes) - 6
            fx2 = max(b[0] + b[2] for b in all_boxes) + 6
            fy2 = max(b[1] + b[3] for b in all_boxes) + 6
            actual_frame_box = (int(fx1), int(fy1), max(1, int(fx2 - fx1)), max(1, int(fy2 - fy1)))
        else:
            actual_frame_box = (rx, ry, rw_c, rh_c)

        return {
            'type': 'product',
            'tmpl_id': tmpl_id,
            'locate_mode': 'pin_grid',
            'angle_deg': angle_deg,
            'group_shift_um': group_shift_um,
            'group_shift_fail': group_shift_fail,
            'frame_box': actual_frame_box,
            'border_touched': False,
            'coarse_pins': coarse_results,
            'pins': pin_results,
            'row_lines': row_lines,
            'col_lines': col_lines,
            'coarse_axes': axes,
        }

    def detect_batch_process(
        self, img, rois_with_ids, dist_thresh, pixel_size,
        offset=(0, 0), locate_mode=None, mark_matched=None
    ):
        self.detect_results = []
        ox, oy = offset
        h_img, w_img = img.shape[:2]
        logger.info(
            f"开始批量检测，接收到 {len(rois_with_ids)} 个检测框，偏移量 {offset}"
            + (f"，定位模式={locate_mode}" if locate_mode else "")
        )

        if pixel_size <= 0:
            pixel_size = 1.0
        margin_px = int(np.ceil(dist_thresh / pixel_size))
        search_margin = max(20, margin_px + 10)

        if not rois_with_ids and locate_mode == 'auto_cavity':
            rois_with_ids = [
                (0, 0, w_img, h_img, tid)
                for tid in ('1', '2')
                if isinstance(self.templates.get(tid), dict)
            ]

        for (rx_o, ry_o, rw, rh, tmpl_id) in rois_with_ids:
            rw_i = max(0, int(round(rw)))
            rh_i = max(0, int(round(rh)))
            rx = max(0, min(int(round(rx_o + ox)), max(0, w_img - rw_i)))
            ry = max(0, min(int(round(ry_o + oy)), max(0, h_img - rh_i)))
            rw_c = min(rw_i, w_img - rx)
            rh_c = min(rh_i, h_img - ry)

            tmpl_data = self.templates.get(tmpl_id)
            if not tmpl_data:
                logger.error(f"无法找到模板: {tmpl_id}")
                self.detect_results.append({'type': 'error', 'box': (rx, ry, rw_c, rh_c), 'msg': f"无模板{tmpl_id}"})
                continue

            params = tmpl_data['params']
            edge_thresh = self.get_edge_thresh(params)
            pin_min, pin_max = self.get_pin_thresh(params)
            if locate_mode in ('edge', 'mark_only', 'pin_grid', 'auto_cavity'):
                mode = locate_mode
            else:
                mode = self.get_locate_mode(params)

            if mode == 'auto_cavity':
                prod_or_fail = self._detect_single_auto_cavity(
                    img, (rx, ry, rw_c, rh_c), tmpl_id, tmpl_data,
                    dist_thresh, pixel_size
                )
                self.detect_results.append(prod_or_fail)
                continue

            if mode == 'pin_grid':
                prod_or_fail = self._detect_single_pin_grid(
                    img, (rx, ry, rw_c, rh_c), tmpl_id, tmpl_data,
                    pin_min, pin_max, dist_thresh, pixel_size, search_margin
                )
                self.detect_results.append(prod_or_fail)
                continue

            if mode == 'mark_only':
                if mark_matched is False:
                    logger.warning(f"模板 {tmpl_id} 为纯Mark定位模式，但 Mark 未配置或匹配失败")
                    self.detect_results.append({
                        'type': 'mark_fail',
                        'box': (rx, ry, rw_c, rh_c),
                        'msg': 'Mark未命中',
                    })
                    continue

                ref_center = tmpl_data.get('ref_frame_center')
                base_boxes = tmpl_data.get('user_frame_boxes') or []
                metal_box = tmpl_data.get('metal_box')
                if base_boxes:
                    base_x, base_y = float(base_boxes[0][0]), float(base_boxes[0][1])
                elif metal_box:
                    base_x, base_y = float(metal_box[0]), float(metal_box[1])
                else:
                    base_x, base_y = float(rx_o), float(ry_o)

                # 若 ROI 与模板基准框一致，shift=(0,0)，直接复用精确亚像素 ref_frame_center；若用户平移复制了多穴 ROI，则同步偏移
                shift_x = (float(rx_o) - base_x) + float(ox)
                shift_y = (float(ry_o) - base_y) + float(oy)
                if ref_center:
                    actual_cx = float(ref_center[0]) + shift_x
                    actual_cy = float(ref_center[1]) + shift_y
                else:
                    actual_cx = rx + rw_c / 2.0
                    actual_cy = ry + rh_c / 2.0

                if metal_box:
                    actual_frame_box = (
                        int(round(metal_box[0] + shift_x)),
                        int(round(metal_box[1] + shift_y)),
                        max(1, int(round(metal_box[2]))),
                        max(1, int(round(metal_box[3]))),
                    )
                else:
                    actual_frame_box = (rx, ry, rw_c, rh_c)
                border_touched = False
            else:
                roi_img = img[ry:ry + rh_c, rx:rx + rw_c]
                edge_info = self._find_edges_scanline_subpixel(
                    roi_img, edge_thresh, params.get('edge_min_len', 20)
                )

                if not edge_info:
                    logger.warning(f"模板 {tmpl_id} 在检测区未找到基准边")
                    self.detect_results.append({'type': 'frame_fail', 'box': (rx, ry, rw_c, rh_c)})
                    continue

                flx, fty, frx, fby, border_touched = edge_info
                ix = int(round(rx + flx))
                iy = int(round(ry + fty))
                iw = max(1, int(round(frx - flx)))
                ih = max(1, int(round(fby - fty)))
                actual_frame_box = (ix, iy, iw, ih)
                # 亚像素浮点基准中心
                actual_cx = rx + (flx + frx) / 2.0
                actual_cy = ry + (fty + fby) / 2.0

            pin_vectors = tmpl_data.get('pin_vectors', [])
            pred_infos = []
            for vec_data in pin_vectors:
                vx, vy = vec_data['vec']
                w_tmpl, h_tmpl = vec_data['size']
                pred_cx = actual_cx + float(vx)
                pred_cy = actual_cy + float(vy)
                pred_box = (
                    int(round(pred_cx - w_tmpl / 2.0)),
                    int(round(pred_cy - h_tmpl / 2.0)),
                    max(1, int(round(w_tmpl))),
                    max(1, int(round(h_tmpl))),
                )
                pred_infos.append((pred_cx, pred_cy, float(w_tmpl), float(h_tmpl), pred_box))

            # 对单个产品在合并后的大 ROI 内仅执行一次轮廓提取：更快且避免邻近 Pin 在小窗边缘被截断
            global_cands = []
            if pred_infos:
                pad_extra = search_margin + 12
                ux1 = max(0, int(np.floor(min(p[0] - p[2] / 2.0 for p in pred_infos) - pad_extra)))
                uy1 = max(0, int(np.floor(min(p[1] - p[3] / 2.0 for p in pred_infos) - pad_extra)))
                ux2 = min(w_img, int(np.ceil(max(p[0] + p[2] / 2.0 for p in pred_infos) + pad_extra)))
                uy2 = min(h_img, int(np.ceil(max(p[1] + p[3] / 2.0 for p in pred_infos) + pad_extra)))
                if ux2 > ux1 and uy2 > uy1:
                    union_roi = img[uy1:uy2, ux1:ux2]
                    local_cands = self._find_pins_with_centroids(
                        union_roi,
                        pin_min,
                        pin_max,
                        params['area_min'],
                    )
                    for c in local_cands:
                        bx, by, bw, bh = c['box']
                        global_cands.append({
                            'box': (ux1 + bx, uy1 + by, bw, bh),
                            'cx': ux1 + c['cx'],
                            'cy': uy1 + c['cy'],
                            'area': c['area'],
                        })

            # 一对一全局最近邻匹配：防止缺失 Pin 误抢相邻正常 Pin，并过滤超大反光斑块
            candidate_pairs = []
            for p_idx, (pred_cx, pred_cy, w_tmpl, h_tmpl, _) in enumerate(pred_infos):
                half_wx = w_tmpl / 2.0 + search_margin
                half_hy = h_tmpl / 2.0 + search_margin
                max_cand_area = max(200.0, 8.0 * w_tmpl * h_tmpl)
                for c_idx, cand in enumerate(global_cands):
                    if cand['area'] > max_cand_area:
                        continue
                    dx_p = cand['cx'] - pred_cx
                    dy_p = cand['cy'] - pred_cy
                    if abs(dx_p) > half_wx or abs(dy_p) > half_hy:
                        continue
                    dist_px = float(np.hypot(dx_p, dy_p))
                    candidate_pairs.append((dist_px, p_idx, c_idx))

            candidate_pairs.sort(key=lambda t: t[0])
            assigned_pin = {}
            used_cands = set()
            for dist_px, p_idx, c_idx in candidate_pairs:
                if p_idx in assigned_pin or c_idx in used_cands:
                    continue
                assigned_pin[p_idx] = (dist_px, global_cands[c_idx])
                used_cands.add(c_idx)

            prod_res = {
                'type': 'product',
                'tmpl_id': tmpl_id,
                'locate_mode': mode,
                'frame_box': actual_frame_box,
                'border_touched': border_touched,
                'pins': [],
            }
            for p_idx, (pred_cx, pred_cy, _, _, pred_box) in enumerate(pred_infos):
                match = assigned_pin.get(p_idx)
                if match is not None:
                    dist_px, cand = match
                    dist_um = dist_px * pixel_size
                    final_box = cand['box']
                    actual_pt = (cand['cx'], cand['cy'])
                else:
                    dist_um = float('inf')
                    final_box = None
                    actual_pt = None

                prod_res['pins'].append({
                    'pred_box': pred_box,
                    'actual_box': final_box,
                    'pred_center': (pred_cx, pred_cy),
                    'actual_center': actual_pt,
                    'dist': dist_um,
                    'status': 'pass' if dist_um <= dist_thresh else 'fail',
                })
            self.detect_results.append(prod_res)
        return self.detect_results

    @staticmethod
    def _longest_true_run(mask_1d):
        """返回 1D 布尔数组中最长连续 True 段的 (length, start_idx, end_idx_exclusive)"""
        if not np.any(mask_1d):
            return 0, 0, 0
        padded = np.empty(mask_1d.size + 2, dtype=np.int8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = mask_1d
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        best = int(np.argmax(lengths))
        return int(lengths[best]), int(starts[best]), int(ends[best])

    @staticmethod
    def _subpixel_edge_pos(outside_vals, inside_vals, thresh_val, base_idx, direction):
        """沿外侧亮像素 -> 内侧暗像素计算阈值线性交点的中位数亚像素位置

        direction = -1 表示交点在 [base_idx - 1, base_idx]（左边/上边）
        direction = +1 表示交点在 [base_idx, base_idx + 1]（右边/下边）
        """
        out_f = outside_vals.astype(np.float64)
        in_f = inside_vals.astype(np.float64)
        valid = (out_f > thresh_val) & (in_f <= thresh_val) & ((out_f - in_f) > 1e-3)
        if not np.any(valid):
            return float(base_idx)
        frac = np.clip((thresh_val - in_f[valid]) / (out_f[valid] - in_f[valid]), 0.0, 1.0)
        return float(base_idx + direction * float(np.median(frac)))

    def _find_edges_scanline_subpixel(self, roi, thresh_val, edge_min_len=20):
        """定向 1D 闭运算抗断点 + 对称扫界 + 亚像素阈值交点细化

        返回 (flx, fty, frx, fby, border_touched) 或 None
        """
        h, w = roi.shape[:2]
        if h < 10 or w < 10:
            return None

        min_len = max(1, int(round(edge_min_len)))
        if min_len > h or min_len > w:
            logger.warning(f"找边最小连续限制({min_len}px)超过ROI尺寸({w}x{h})，无法找到基准边")
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        t_val = float(thresh_val)
        _, binary = cv2.threshold(blurred, int(round(t_val)), 255, cv2.THRESH_BINARY)

        # 定向 1D 闭运算：仅沿边缘切向桥接 1px 亮噪点/反光断点，法向边位 0 偏移
        dark = (binary < 128).astype(np.uint8)
        dark_v = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)) > 0
        dark_h = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)) > 0

        skip = 2
        lx = rx = ty = by = None
        l_seg = r_seg = t_seg = b_seg = (0, 0)

        for x in range(skip, w - skip):
            length, s, e = self._longest_true_run(dark_v[:, x])
            if length >= min_len:
                lx, l_seg = x, (s, e)
                break

        for x in range(w - 1 - skip, skip - 1, -1):
            length, s, e = self._longest_true_run(dark_v[:, x])
            if length >= min_len:
                rx, r_seg = x, (s, e)
                break

        for y in range(skip, h - skip):
            length, s, e = self._longest_true_run(dark_h[y, :])
            if length >= min_len:
                ty, t_seg = y, (s, e)
                break

        for y in range(h - 1 - skip, skip - 1, -1):
            length, s, e = self._longest_true_run(dark_h[y, :])
            if length >= min_len:
                by, b_seg = y, (s, e)
                break

        if lx is None or rx is None or ty is None or by is None:
            return None
        if rx - lx < 5 or by - ty < 5:
            return None

        border_touched = (lx == skip or rx == w - 1 - skip or ty == skip or by == h - 1 - skip)
        if border_touched:
            logger.warning(f"检测到的基准边紧贴ROI边界({lx},{ty},{rx},{by} / {w}x{h})，工件可能偏出ROI")

        flx = self._subpixel_edge_pos(blurred[l_seg[0]:l_seg[1], lx - 1], blurred[l_seg[0]:l_seg[1], lx], t_val, lx, -1.0)
        frx = self._subpixel_edge_pos(blurred[r_seg[0]:r_seg[1], rx + 1], blurred[r_seg[0]:r_seg[1], rx], t_val, rx, +1.0)
        fty = self._subpixel_edge_pos(blurred[ty - 1, t_seg[0]:t_seg[1]], blurred[ty, t_seg[0]:t_seg[1]], t_val, ty, -1.0)
        fby = self._subpixel_edge_pos(blurred[by + 1, b_seg[0]:b_seg[1]], blurred[by, b_seg[0]:b_seg[1]], t_val, by, +1.0)
        return (flx, fty, frx, fby, border_touched)

    def _find_edges_scanline(self, roi, thresh_val, edge_min_len=20):
        info = self._find_edges_scanline_subpixel(roi, thresh_val, edge_min_len)
        if info is None:
            return None
        flx, fty, frx, fby, _ = info
        lx = int(round(flx))
        ty = int(round(fty))
        ew = int(round(frx - flx))
        eh = int(round(fby - fty))
        if ew < 5 or eh < 5:
            return None
        return (lx, ty, ew, eh)

    def _find_pins_with_centroids(self, roi, t_min, t_max, a_min):
        """提取 Pin 候选（含 boundingRect、灰度加权亚像素质心与面积）；+0.5 与 boundingRect 中心坐标系对齐"""
        if roi is None or roi.size == 0:
            return []
        lo = int(round(min(t_min, t_max)))
        hi = int(round(max(t_min, t_max)))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        mask = cv2.inRange(gray, lo, hi)
        if float(a_min) >= 5.0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        results = []
        if not cnts or hier is None:
            return results
        rh, rw = gray.shape[:2]
        use_gray_weight = (hi >= 255)
        for idx_cnt, c in enumerate(cnts):
            # RETR_CCOMP: parent == -1 表示所有白色前景连通域外轮廓（即使嵌套在闭合亮色金属外框的暗腔内也能正常检出）
            if hier[0][idx_cnt][3] != -1:
                continue
            area = float(cv2.contourArea(c))
            bx, by, bw, bh = cv2.boundingRect(c)
            if area < 1.0 and float(a_min) < 5.0:
                # 1~2px 极小亮点 contourArea 为 0，改用实际亮像素个数作为面积
                area = float(cv2.countNonZero(mask[by:by + bh, bx:bx + bw]))
            if area < a_min:
                continue
            cx = cy = None
            if use_gray_weight:
                # 1px 外扩以纳入边缘过渡灰阶，计算扣底后的灰度加权亚像素质心（像素中心 +0.5 对齐 boundingRect）
                px1 = max(0, bx - 1)
                py1 = max(0, by - 1)
                px2 = min(rw, bx + bw + 1)
                py2 = min(rh, by + bh + 1)
                c_mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
                cv2.drawContours(c_mask, [c - np.array([[[px1, py1]]])], -1, 255, -1)
                dil_mask = cv2.dilate(c_mask, np.ones((3, 3), np.uint8), iterations=1)
                patch = gray[py1:py2, px1:px2].astype(np.float64)
                ring = (dil_mask > 0) & (c_mask == 0)
                bg = float(np.median(patch[ring])) if np.any(ring) else float(lo)
                bg = min(bg, float(lo))
                weights = np.clip(patch - bg, 0.0, None) * (dil_mask > 0)
                w_sum = float(np.sum(weights))
                if w_sum > 1e-6:
                    ys, xs = np.indices(weights.shape, dtype=np.float64)
                    cx = px1 + float(np.sum(weights * (xs + 0.5)) / w_sum)
                    cy = py1 + float(np.sum(weights * (ys + 0.5)) / w_sum)
            if cx is None or cy is None:
                m = cv2.moments(c)
                if m['m00'] > 1e-6:
                    cx = float(m['m10'] / m['m00']) + 0.5
                    cy = float(m['m01'] / m['m00']) + 0.5
                else:
                    cx = bx + bw / 2.0
                    cy = by + bh / 2.0
            results.append({'box': (bx, by, bw, bh), 'cx': cx, 'cy': cy, 'area': area})
        return results

    def _find_pins(self, roi, t_min, t_max, a_min):
        return [item['box'] for item in self._find_pins_with_centroids(roi, t_min, t_max, a_min)]
