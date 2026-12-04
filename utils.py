import os
import re
import cv2
import logging
from datetime import datetime

logger = logging.getLogger("Utils")

_INVALID_PATH_CHARS = re.compile(r'[\\/:*?"<>|\r\n\t]+')


def _sanitize_name(value, fallback=""):
    cleaned = _INVALID_PATH_CHARS.sub("_", (value or "").strip()).strip(". ")
    return cleaned if cleaned else fallback


def save_detection_result(cv_img, test_rois, detect_results, is_ok, save_path, task_order, current_sn, emp_id, raw_img=None):
    """保存检测的原始图像与叠加标记了结果的图像"""
    if not save_path or not os.path.exists(save_path):
        return

    safe_task = _sanitize_name(task_order, fallback="未命名任务")
    safe_sn = _sanitize_name(current_sn, fallback="")

    task_dir = os.path.join(save_path, safe_task)
    raw_dir = os.path.join(task_dir, "raw")
    ok_dir = os.path.join(task_dir, "ok")
    ng_dir = os.path.join(task_dir, "ng")

    for d in [raw_dir, ok_dir, ng_dir]:
        os.makedirs(d, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{safe_sn}_{ts}.jpg" if safe_sn else f"{ts}.jpg"

    raw_src = raw_img if raw_img is not None else cv_img
    raw_path = os.path.join(raw_dir, file_name)
    ok_raw, buf_raw = cv2.imencode('.jpg', raw_src)
    if ok_raw:
        buf_raw.tofile(raw_path)
    else:
        logger.warning(f"原始图像编码失败: {raw_path}")

    res_img = cv_img.copy()

    # 绘制测试框
    for (x, y, w, h, tid) in test_rois:
        color = (255, 255, 0) if tid == '1' else (255, 0, 255)
        cv2.rectangle(res_img, (x, y), (x+w, y+h), color, 1)
        cv2.putText(res_img, f"T{tid}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    # 绘制检测结果状态
    for res in detect_results:
        if res['type'] in ['error', 'frame_fail', 'mark_fail', 'coarse_fail', 'cavity_fail']:
            bx, by, bw, bh = res['box']
            cv2.rectangle(res_img, (bx, by), (bx+bw, by+bh), (0, 0, 255), 2)
            label_map = {
                'mark_fail': 'Mark Fail',
                'coarse_fail': 'Coarse Fail',
                'cavity_fail': 'Cavity Fail',
            }
            label = label_map.get(res['type'], 'Fail')
            cv2.putText(res_img, label, (bx, max(16, by-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif res['type'] == 'product':
            fx, fy, fw, fh = res['frame_box']
            lmode = res.get('locate_mode', 'edge')
            if lmode == 'auto_cavity' and res.get('cavity_quad'):
                import numpy as _np
                qpts = _np.round(_np.asarray(res['cavity_quad'], dtype=_np.float64)).astype(_np.int32)
                cv2.polylines(res_img, [qpts], True, (255, 200, 0), 2)
            else:
                cv2.rectangle(res_img, (fx, fy), (fx+fw, fy+fh), (255, 0, 0), 1)
            if lmode in ('pin_grid', 'auto_cavity'):
                for rl in res.get('row_lines', []):
                    p1 = (int(round(rl['p1'][0])), int(round(rl['p1'][1])))
                    p2 = (int(round(rl['p2'][0])), int(round(rl['p2'][1])))
                    cv2.line(res_img, p1, p2, (140, 140, 60), 1)
                for cl in res.get('col_lines', []):
                    p1 = (int(round(cl['p1'][0])), int(round(cl['p1'][1])))
                    p2 = (int(round(cl['p2'][0])), int(round(cl['p2'][1])))
                    cv2.line(res_img, p1, p2, (140, 140, 60), 1)
                for ax_p1, ax_p2 in res.get('coarse_axes', []):
                    cv2.line(
                        res_img,
                        (int(round(ax_p1[0])), int(round(ax_p1[1]))),
                        (int(round(ax_p2[0])), int(round(ax_p2[1]))),
                        (0, 80, 255), 1,
                    )
                for cp in res.get('coarse_pins', []):
                    st_c = cp.get('status', 'pass')
                    cc = (255, 220, 0) if st_c == 'pass' else ((0, 165, 255) if st_c in ('weak', 'deform') else (0, 0, 255))
                    box = cp['actual_box'] or cp['pred_box']
                    cv2.rectangle(res_img, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), cc, 2)
                    if st_c != 'pass':
                        if not cp['actual_box']:
                            txt = f"{cp.get('label','M')} Lost"
                        elif st_c == 'weak':
                            txt = f"{cp.get('label','M')} Weak"
                        elif st_c == 'deform':
                            txt = f"{cp.get('label','M')} Area"
                        else:
                            txt = f"{cp.get('label','M')} {cp['dist']:.1f}um"
                        cv2.putText(res_img, txt, (box[0], max(12, box[1]-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cc, 1)
                if lmode == 'auto_cavity':
                    hdr = f"AutoCavity {res.get('angle_deg', 0.0):+.2f}deg ch={res.get('pin_channel', 'gray')}"
                    hdr_c = (255, 220, 0)
                else:
                    hdr = f"Grid {res.get('angle_deg', 0.0):+.2f}deg"
                    if res.get('group_shift_fail'):
                        hdr += f" SHIFT {res.get('group_shift_um', 0.0):.1f}um"
                    hdr_c = (0, 0, 255) if res.get('group_shift_fail') else (255, 220, 0)
                cv2.putText(res_img, hdr, (fx, max(12, fy-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hdr_c, 1)
            dense = len(res.get('pins', [])) > 16
            for p in res['pins']:
                st = p.get('status', 'pass')
                c = (0, 255, 0) if st == 'pass' else ((0, 165, 255) if st in ('weak', 'deform') else (0, 0, 255))
                px, py, pw, ph = p['pred_box']
                cv2.rectangle(res_img, (px, py), (px+pw, py+ph), (0, 255, 255), 1)
                lbl = p.get('label', '')
                if p['actual_box']:
                    ax, ay, aw, ah = p['actual_box']
                    cv2.rectangle(res_img, (ax, ay), (ax+aw, ay+ah), c, 2 if st != 'pass' else 1)
                    if st != 'pass' or not dense:
                        if st == 'weak':
                            txt = f"{lbl} Weak({p.get('snr', 0):.1f})".strip()
                        elif st == 'deform':
                            txt = f"{lbl} Area({p.get('area_ratio', 0)*100:.0f}%)".strip()
                        else:
                            txt = f"{lbl} {p['dist']:.1f}um".strip()
                        cv2.putText(res_img, txt, (ax, max(12, ay-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
                else:
                    txt = f"{lbl} Lost".strip()
                    cv2.putText(res_img, txt, (px, max(12, py-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    target_dir = ok_dir if is_ok else ng_dir
    res_path = os.path.join(target_dir, file_name)
    ok_res, buf_res = cv2.imencode('.jpg', res_img)
    if ok_res:
        buf_res.tofile(res_path)
    else:
        logger.warning(f"结果图像编码失败: {res_path}")
    
    logger.info(f"图片自动归档完成 (任务令: {safe_task}, 员工号: {emp_id if emp_id else '无'}): {file_name} -> {target_dir}")