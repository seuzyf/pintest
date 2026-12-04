import cv2
import numpy as np
import json
import base64
import logging

logger = logging.getLogger("VisionEngine")


class VisionEngine:
    # ---- Mark匹配 / 对齐参数 ----
    MARK_SCORE_LOCAL = 0.70     # 阶段1: 局部窗口(原位置±外扩)匹配阈值
    MARK_SCORE_GLOBAL = 0.75    # 阶段2: 全图搜索匹配阈值(搜索空间大,要求更严防误匹配)
    MARK_INLIER_PX = 30.0       # 多Mark偏移一致性容差(px),用于剔除误匹配
    MARK_MAX_ROT_DEG = 15.0     # 矫正允许的最大旋转角(度),超出视为误匹配
    MARK_MIN_SCALE = 0.90       # 矫正允许的缩放下限
    MARK_MAX_SCALE = 1.10       # 矫正允许的缩放上限

    def __init__(self):
        self.templates = {'1': None, '2': None}
        self.marks = []
        self.preview_results = [] 
        self.detect_results = []

    def load_template_file(self, filepath):
        try:
            logger.info(f"正在加载模板文件: {filepath}")
            with open(filepath, 'r') as f:
                data = json.load(f)
                
            if "pin_vectors" in data:
                # 旧版单模板文件: 重建字典, 避免残留上一次的marks
                self.templates = {'1': data, '2': None}
            else:
                self.templates = data
                
            self.marks = []
            if 'marks' in self.templates:
                for m in self.templates['marks']:
                    img_cv = self._decode_img(m['img_b64'])
                    self.marks.append({
                        'box': m['box'],
                        'img_cv2': img_cv,
                        'img_b64': m['img_b64']
                    })

            c1 = len(self.templates.get('1', {}).get('pin_vectors', [])) if self.templates.get('1') else 0
            c2 = len(self.templates.get('2', {}).get('pin_vectors', [])) if self.templates.get('2') else 0
            m_cnt = len(self.marks)
            logger.info(f"模板加载成功 | T1: {c1} Pins, T2: {c2} Pins, Marks: {m_cnt}")
            return True, f"模板加载成功 | T1: {c1} Pins, T2: {c2} Pins | Mark点: {m_cnt}个"
        except Exception as e:
            logger.error(f"模板加载失败: {str(e)}")
            return False, f"模板加载失败: {str(e)}"

    def set_marks(self, img, mark_boxes):
        """根据Mark框(重新)生成引擎内Mark模板, 并同步为JSON安全的 templates['marks']。
        img为None或mark_boxes为空 -> 清空Mark。
        必须用模板标准图(img)取图, 避免把实时画面内容固化进Mark模板。"""
        self.marks = []
        json_marks = []
        if img is not None and mark_boxes:
            h_img, w_img = img.shape[:2]
            for box in mark_boxes:
                x, y, w, h = [int(v) for v in box]
                x_c = max(0, min(x, w_img - 1))
                y_c = max(0, min(y, h_img - 1))
                w_c = max(1, min(w, w_img - x_c))
                h_c = max(1, min(h, h_img - y_c))

                roi = img[y_c:y_c+h_c, x_c:x_c+w_c]
                if roi.size == 0:
                    continue
                b64 = self._encode_img(roi)
                self.marks.append({
                    'box': (x, y, w, h),
                    'img_cv2': roi.copy(),
                    'img_b64': b64
                })
                json_marks.append({
                    'box': (x, y, w, h),
                    'img_b64': b64
                })
        self.templates['marks'] = json_marks
        logger.info(f"Mark模板已同步: {len(self.marks)} 个")
        return len(self.marks)

    def save_template(self, filepath, img, mark_boxes):
        if not self.templates['1'] and not self.templates['2']:
            logger.warning("尝试保存模板时没有任何数据")
            raise ValueError("没有任何模板数据")

        # 同时生成 img_cv2(供本会话直接检测) 与 JSON安全副本(写入文件),
        # 修复旧版保存后 self.marks 缺少 img_cv2 导致 match_marks 崩溃的问题
        self.set_marks(img, mark_boxes)

        with open(filepath, 'w') as f:
            json.dump(self.templates, f)
        logger.info(f"模板已保存至: {filepath}")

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
        return float(np.sqrt((cA_x - cB_x)**2 + (cA_y - cB_y)**2))

    def process_all_templates(self, img, all_boxes, params):
        self.preview_results = []
        prev_marks = self.templates.get('marks') if isinstance(self.templates, dict) else None
        self.templates = {'1': None, '2': None}
        if prev_marks is not None:
            self.templates['marks'] = prev_marks  # 重新生成模板时保留已录入的Mark
        info = []
        logger.info("开始生成模板特征...")
        
        if all_boxes['frame_1'] and all_boxes['pin_1']:
            res1 = self._generate_single_template(img, all_boxes['frame_1'], all_boxes['pin_1'], params)
            self.templates['1'] = res1['data']
            self.preview_results.append({'id': '1', 'res': res1['preview']})
            info.append(f"T1: {len(res1['data']['pin_vectors'])} Pins")
            
        if all_boxes['frame_2'] and all_boxes['pin_2']:
            res2 = self._generate_single_template(img, all_boxes['frame_2'], all_boxes['pin_2'], params)
            self.templates['2'] = res2['data']
            self.preview_results.append({'id': '2', 'res': res2['preview']})
            info.append(f"T2: {len(res2['data']['pin_vectors'])} Pins")
            
        return " | ".join(info) if info else "未画完整的框"

    def _generate_single_template(self, img, frame_boxes, pin_boxes, params):
        h_img, w_img = img.shape[:2]
        found_frames = []
        for fx, fy, fw, fh in frame_boxes:
            roi = img[fy:fy+fh, fx:fx+fw]
            edge_box = self._find_edges_scanline(roi, params['thresh_min'], params.get('edge_min_len', 20))
            if edge_box:
                found_frames.append((fx + edge_box[0], fy + edge_box[1], edge_box[2], edge_box[3]))
        if not found_frames: 
            raise ValueError("某模板未找到基准边")

        min_x = min(f[0] for f in found_frames); min_y = min(f[1] for f in found_frames)
        max_x = max(f[0] + f[2] for f in found_frames); max_y = max(f[1] + f[3] for f in found_frames)
        ref_center = (int((min_x + max_x)/2), int((min_y + max_y)/2))
        
        found_pins = []
        for px, py, pw, ph in pin_boxes:
            pins_rel = self._find_pins(img[py:py+ph, px:px+pw], params['thresh_min'], params['thresh_max'], params['area_min'])
            for p in pins_rel: found_pins.append((px + p[0], py + p[1], p[2], p[3]))

        vectors = []
        for px, py, pw, ph in found_pins:
            vectors.append({"vec": (px + pw/2 - ref_center[0], py + ph/2 - ref_center[1]), "size": (pw, ph)})
            
        metal_box = (min_x, min_y, max_x-min_x, max_y-min_y)
        
        return {
            'data': {
                "ref_frame_center": ref_center, 
                "pin_vectors": vectors, 
                "params": params, 
                "metal_box": metal_box,
                "user_frame_boxes": frame_boxes,
                "frame_sizes": [(f[2], f[3]) for f in found_frames]
            },
            'preview': {
                'dashed_lines': [(min_x, 0, min_x, h_img), (max_x, 0, max_x, h_img), (0, min_y, w_img, min_y), (0, max_y, w_img, max_y)],
                'ref_center': ref_center, 'pins': found_pins, 'metal_box': metal_box
            }
        }

    def _match_mark_points(self, frame, exp_pct):
        """
        逐个匹配Mark点, 两阶段搜索:
          阶段1: 仅在Mark原位置±exp_pct%的局部窗口内搜索(快, 适合小幅偏移)
          阶段2: 局部失败则全图搜索(覆盖大摆放偏差; 用更严阈值防止误匹配)
        返回 [(tpl_cx, tpl_cy, cur_cx, cur_cy, score), ...]
        """
        if not self.marks or frame is None:
            return []
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        H, W = img_gray.shape[:2]
        exp_ratio = max(0.0, float(exp_pct)) / 100.0
        matches = []
        claimed = []  # 已占用的匹配位置(防止多个外观相同的Mark串到同一实例)
        for mark in self.marks:
            tpl = mark.get('img_cv2')
            if tpl is None and mark.get('img_b64'):
                try:
                    tpl = self._decode_img(mark['img_b64'])
                    mark['img_cv2'] = tpl
                except Exception:
                    tpl = None
            if tpl is None:
                continue
            if len(tpl.shape) == 3:
                tpl = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
            th, tw = tpl.shape[:2]
            if th < 5 or tw < 5 or th > H or tw > W:
                continue
            mx, my, mw, mh = [int(v) for v in mark['box']]
            tpl_cx, tpl_cy = mx + tw / 2.0, my + th / 2.0
            best = None
            mask_r = float(max(tw, th))
            # 阶段1: 局部窗口快搜 (与旧版相同的窗口逻辑)
            ew, eh = int(mw * exp_ratio), int(mh * exp_ratio)
            sx, sy = max(0, mx - ew), max(0, my - eh)
            ex, ey = min(W, mx + mw + ew), min(H, my + mh + eh)
            roi = img_gray[sy:ey, sx:ex]
            if roi.shape[0] >= th and roi.shape[1] >= tw:
                res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= self.MARK_SCORE_LOCAL:
                    best = (float(max_val), sx + max_loc[0], sy + max_loc[1])
            # 阶段2: 全图搜索(屏蔽已占用位置, 防止外观相同的Mark互相串位)
            if best is None:
                res = cv2.matchTemplate(img_gray, tpl, cv2.TM_CCOEFF_NORMED)
                for _ in range(len(claimed) + 2):
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val < self.MARK_SCORE_GLOBAL:
                        break
                    cand_cx = max_loc[0] + tw / 2.0
                    cand_cy = max_loc[1] + th / 2.0
                    if any((cand_cx - ccx) ** 2 + (cand_cy - ccy) ** 2 < mask_r * mask_r
                           for ccx, ccy in claimed):
                        my0 = max(0, max_loc[1] - int(mask_r))
                        mx0 = max(0, max_loc[0] - int(mask_r))
                        my1 = min(res.shape[0], max_loc[1] + int(mask_r) + 1)
                        mx1 = min(res.shape[1], max_loc[0] + int(mask_r) + 1)
                        res[my0:my1, mx0:mx1] = -2.0
                        continue
                    best = (float(max_val), max_loc[0], max_loc[1])
                    break
            # 阶段1结果若撞上已匹配实例, 丢弃并交给阶段2屏蔽后再搜
            if best is not None:
                bcx, bcy = best[1] + tw / 2.0, best[2] + th / 2.0
                if any((bcx - ccx) ** 2 + (bcy - ccy) ** 2 < mask_r * mask_r
                       for ccx, ccy in claimed):
                    best = None
            if best is None:
                logger.info(f"Mark未匹配: box={mark['box']}")
                continue
            score, px_, py_ = best
            claimed.append((px_ + tw / 2.0, py_ + th / 2.0))
            matches.append((tpl_cx, tpl_cy, px_ + tw / 2.0, py_ + th / 2.0, score))
            logger.info(f"Mark匹配: box={mark['box']}, score={score:.3f}, "
                        f"offset=({px_ + tw / 2.0 - tpl_cx:.1f}, {py_ + th / 2.0 - tpl_cy:.1f})")
        return matches

    @classmethod
    def _inlier_matches(cls, matches):
        """以最高分匹配为锚, 剔除偏移不一致的误匹配"""
        if len(matches) <= 1:
            return list(matches)
        ordered = sorted(matches, key=lambda m: m[4], reverse=True)
        anchor = ordered[0]
        ax, ay = anchor[2] - anchor[0], anchor[3] - anchor[1]
        inliers = []
        for m in ordered:
            ddx = (m[2] - m[0]) - ax
            ddy = (m[3] - m[1]) - ay
            if ddx * ddx + ddy * ddy <= cls.MARK_INLIER_PX ** 2:
                inliers.append(m)
        return inliers

    @staticmethod
    def _similarity_two(src, dst):
        """由两组对应点直接解相似变换(旋转+均匀缩放+平移), src->dst"""
        s = dst[1] - dst[0]
        t = src[1] - src[0]
        ns = float(np.linalg.norm(s))
        nt = float(np.linalg.norm(t))
        if ns < 1e-6 or nt < 1e-6:
            return None
        scale = ns / nt
        ang = np.arctan2(s[1], s[0]) - np.arctan2(t[1], t[0])
        c, sn = np.cos(ang) * scale, np.sin(ang) * scale
        tr = dst[0] - np.array([c * src[0][0] - sn * src[0][1],
                                sn * src[0][0] + c * src[0][1]])
        return np.float32([[c, -sn, tr[0]], [sn, c, tr[1]]])

    def match_marks(self, frame, exp_pct):
        """
        兼容接口: 判断Mark点是否匹配成功, 并计算最优位移偏移量。
        优化后的算法流程:
          1. 两阶段模板匹配 (局部窗口 -> 全图)
          2. 多Mark一致子集筛选(剔除误匹配)
          3. 中位数偏移计算
        返回: (bool, (dx, dy)) — dx/dy 为产品相对模板的偏移(像素)
        """
        matches = self._match_mark_points(frame, exp_pct)
        inliers = self._inlier_matches(matches)
        if not inliers:
            return False, (0, 0)
        dx = float(np.median([m[2] - m[0] for m in inliers]))
        dy = float(np.median([m[3] - m[1] for m in inliers]))
        return True, (int(round(dx)), int(round(dy)))

    def estimate_alignment(self, frame, exp_pct):
        """
        估计"当前帧 -> 模板坐标"的对齐变换(平移+旋转)。
        返回 (ok, M, info): M为2x3 float32, 可直接用于 cv2.warpAffine(frame, M, ...)。
        仅1个Mark或拟合失败时退化为纯平移; 完全匹配不到Mark时返回 (False, None, info)。
        """
        matches = self._match_mark_points(frame, exp_pct)
        info = {'scores': [round(m[4], 3) for m in matches], 'n': len(matches)}
        if not matches:
            return False, None, info
        dxs = [m[2] - m[0] for m in matches]
        dys = [m[3] - m[1] for m in matches]
        dx, dy = float(np.median(dxs)), float(np.median(dys))
        info.update({'dx': round(dx, 1), 'dy': round(dy, 1), 'angle': 0.0, 'scale': 1.0})
        src = np.array([[m[2], m[3]] for m in matches], dtype=np.float64)
        dst = np.array([[m[0], m[1]] for m in matches], dtype=np.float64)
        M = None
        if len(matches) >= 3:
            try:
                M, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32),
                                                   method=cv2.RANSAC, ransacReprojThreshold=5.0)
            except Exception as e:
                logger.warning(f"仿射估计异常，回退平移矫正: {e}")
                M = None
        elif len(matches) == 2:
            M = self._similarity_two(src, dst)
        if M is not None:
            M = np.asarray(M, dtype=np.float32)
            scale = float(np.hypot(M[0, 0], M[1, 0]))
            angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
            if not (self.MARK_MIN_SCALE <= scale <= self.MARK_MAX_SCALE
                    and abs(angle) <= self.MARK_MAX_ROT_DEG):
                logger.warning(f"对齐变换异常(旋转{angle:.1f}°, 缩放{scale:.3f})，回退平移矫正")
                M = None
            else:
                info.update({'angle': round(angle, 2), 'scale': round(scale, 4)})
        if M is None:
            inliers = self._inlier_matches(matches)
            dx = float(np.median([m[2] - m[0] for m in inliers]))
            dy = float(np.median([m[3] - m[1] for m in inliers]))
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            info.update({'dx': round(dx, 1), 'dy': round(dy, 1)})
        logger.info(f"Mark对齐估计: {info}")
        return True, M, info

    def detect_batch_process(self, img, rois_with_ids, dist_thresh, pixel_size, offset=(0,0)):
        self.detect_results = []
        ox, oy = offset
        logger.info(f"开始批量检测，接收到 {len(rois_with_ids)} 个检测框，偏移量 {offset}")
        
        if pixel_size <= 0: pixel_size = 1.0 
        margin_px = int(dist_thresh / pixel_size)
        search_margin = max(20, margin_px + 10) 
        wide_margin = min(max(search_margin * 3, 60), 150)
        
        for (rx_o, ry_o, rw, rh, tmpl_id) in rois_with_ids:
            rx = int(rx_o + ox)
            ry = int(ry_o + oy)
            rx = max(0, min(rx, img.shape[1] - rw))
            ry = max(0, min(ry, img.shape[0] - rh))

            tmpl_data = self.templates.get(tmpl_id)
            if not tmpl_data:
                logger.error(f"无法找到模板: {tmpl_id}")
                self.detect_results.append({'type': 'error', 'box': (rx,ry,rw,rh), 'msg': f"无模板{tmpl_id}"})
                continue
                
            params = tmpl_data['params']
            roi_img = img[ry:ry+rh, rx:rx+rw]
            edge_box_rel = self._find_edges_scanline(roi_img, params['thresh_min'], params.get('edge_min_len', 20))
            
            if not edge_box_rel:
                logger.warning(f"模板 {tmpl_id} 在检测区未找到基准边")
                self.detect_results.append({'type': 'frame_fail', 'box': (rx,ry,rw,rh)})
                continue

            ex, ey, ew, eh = edge_box_rel

            # 基准边尺寸合理性校验: 防止把噪声/残缺边缘当成产品边框(否则中心点偏移导致全部Pin误判)
            sizes = tmpl_data.get('frame_sizes')
            if not sizes and tmpl_data.get('metal_box'):
                mb = tmpl_data['metal_box']
                sizes = [(mb[2], mb[3])]
            if sizes and not any(
                abs(ew - fw) <= max(25, int(0.30 * fw)) and abs(eh - fh) <= max(25, int(0.30 * fh))
                for fw, fh in sizes
            ):
                logger.warning(f"模板 {tmpl_id} 基准边尺寸异常: 检出({ew}x{eh}) vs 模板{sizes}")
                self.detect_results.append({'type': 'frame_fail', 'box': (rx,ry,rw,rh)})
                continue

            actual_frame_box = (rx + ex, ry + ey, ew, eh)
            actual_center = (actual_frame_box[0] + ew/2, actual_frame_box[1] + eh/2)
            
            prod_res = {'type': 'product', 'tmpl_id': tmpl_id, 'frame_box': actual_frame_box, 'pins': []}
            for vec_data in tmpl_data['pin_vectors']:
                vx, vy = vec_data['vec']
                w_tmpl, h_tmpl = vec_data['size']
                pred_cx, pred_cy = actual_center[0] + vx, actual_center[1] + vy
                pred_box = (int(pred_cx - w_tmpl/2), int(pred_cy - h_tmpl/2), int(w_tmpl), int(h_tmpl))
                
                final_box, dist_um = self._search_pin(img, pred_box, params, search_margin, pixel_size)
                # 首轮未命中或超差时, 用更宽窗口再搜一次(仍取距预测点最近者, 不会把邻近Pin误判为通过)
                if wide_margin > search_margin and dist_um > dist_thresh:
                    wb, wd = self._search_pin(img, pred_box, params, wide_margin, pixel_size)
                    if wd < dist_um:
                        final_box, dist_um = wb, wd
                
                prod_res['pins'].append({
                    'pred_box': pred_box, 'actual_box': final_box,
                    'dist': dist_um, 'status': 'pass' if dist_um <= dist_thresh else 'fail'
                })
            self.detect_results.append(prod_res)
        return self.detect_results

    def _search_pin(self, img, pred_box, params, margin, pixel_size):
        """在预测框±margin范围内搜索最接近的Pin, 返回 (实际框, 距离um)"""
        sx = max(0, int(pred_box[0] - margin)); sy = max(0, int(pred_box[1] - margin))
        sw = int(pred_box[2] + margin*2); sh = int(pred_box[3] + margin*2)
        sx = min(sx, img.shape[1]-1); sy = min(sy, img.shape[0]-1)

        roi_search = img[sy:sy+sh, sx:sx+sw]
        cands = self._find_pins(roi_search, params['thresh_min'], params['thresh_max'], params['area_min'])

        final_box, dist_um = None, float('inf')
        if cands:
            pred_rel = (pred_box[0]-sx, pred_box[1]-sy, pred_box[2], pred_box[3])
            best_c = min(cands, key=lambda c: self.calculate_center_distance(pred_rel, c))
            pixel_dist = self.calculate_center_distance(pred_rel, best_c)
            dist_um = pixel_dist * pixel_size
            final_box = (sx + best_c[0], sy + best_c[1], best_c[2], best_c[3])
        return final_box, dist_um

    def _find_edges_scanline(self, roi, thresh_val, edge_min_len=20):
        h, w = roi.shape[:2]
        if h < 10 or w < 10: return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, int(thresh_val), 255, cv2.THRESH_BINARY)
        
        # 计算指定数组中“连续暗像素(即产品本身)”的最大长度
        def get_max_continuous_zeros(arr):
            is_zero = (arr < 128)
            if not np.any(is_zero): return 0
            padded = np.pad(is_zero, (1, 1), 'constant', constant_values=False)
            diff = np.diff(padded.astype(int))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            return np.max(ends - starts)

        lx = rx = ty = by = None
        
        # 从左外侧向内搜索
        for x in range(2, w):
            if get_max_continuous_zeros(binary[:, x]) >= edge_min_len:
                lx = x
                break
        
        # 从右外侧向内搜索
        for x in range(w - 3, -1, -1):
            if get_max_continuous_zeros(binary[:, x]) >= edge_min_len:
                rx = x
                break
                
        # 从上外侧向内搜索
        for y in range(2, h):
            if get_max_continuous_zeros(binary[y, :]) >= edge_min_len:
                ty = y
                break
                
        # 从下外侧向内搜索
        for y in range(h - 3, -1, -1):
            if get_max_continuous_zeros(binary[y, :]) >= edge_min_len:
                by = y
                break

        # 四条边必须都找到, 否则视为未找到
        # (旧版默认 lx=0,rx=w-1,ty=0,by=h-1, 会把整个ROI冒充基准边框 -> 中心点错误 -> 全部Pin Lost)
        if lx is None or rx is None or ty is None or by is None: return None
        if rx - lx < 5 or by - ty < 5: return None
        return (int(lx), int(ty), int(rx - lx), int(by - ty))

    def _find_pins(self, roi, t_min, t_max, a_min):
        if roi.size == 0: return []
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), int(t_min), int(t_max))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= a_min]
