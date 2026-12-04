import os
import cv2
import logging
from datetime import datetime

logger = logging.getLogger("Utils")

def save_detection_result(cv_img, test_rois, detect_results, is_ok, save_path, task_order, current_sn, emp_id):
    """保存检测的原始图像与叠加标记了结果的图像"""
    if not save_path or not os.path.exists(save_path):
        return

    if not task_order:
        task_order = "未命名任务"

    task_dir = os.path.join(save_path, task_order)
    raw_dir = os.path.join(task_dir, "raw")
    ok_dir = os.path.join(task_dir, "ok")
    ng_dir = os.path.join(task_dir, "ng")

    for d in [raw_dir, ok_dir, ng_dir]:
        os.makedirs(d, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sn_str = current_sn if current_sn else ''
    file_name = f"{sn_str}_{ts}.jpg" if sn_str else f"{ts}.jpg"

    raw_path = os.path.join(raw_dir, file_name)
    cv2.imencode('.jpg', cv_img)[1].tofile(raw_path)

    res_img = cv_img.copy()

    # 绘制测试框
    for (x, y, w, h, tid) in test_rois:
        color = (255, 255, 0) if tid == '1' else (255, 0, 255)
        cv2.rectangle(res_img, (x, y), (x+w, y+h), color, 1)
        cv2.putText(res_img, f"T{tid}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    # 绘制检测结果状态
    for res in detect_results:
        if res['type'] in ['error', 'frame_fail']:
            bx, by, bw, bh = res['box']
            cv2.rectangle(res_img, (bx, by), (bx+bw, by+bh), (0, 0, 255), 2)
            cv2.putText(res_img, "Fail", (bx, by-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif res['type'] == 'product':
            fx, fy, fw, fh = res['frame_box']
            cv2.rectangle(res_img, (fx, fy), (fx+fw, fy+fh), (255, 0, 0), 1)
            for p in res['pins']:
                c = (0, 255, 0) if p['status'] == 'pass' else (0, 0, 255)
                px, py, pw, ph = p['pred_box']
                cv2.rectangle(res_img, (px, py), (px+pw, py+ph), (0, 255, 255), 1)
                if p['actual_box']:
                    ax, ay, aw, ah = p['actual_box']
                    cv2.rectangle(res_img, (ax, ay), (ax+aw, ay+ah), c, 2)
                    cv2.putText(res_img, f"{p['dist']:.1f}um", (ax, ay-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
                else:
                    cv2.putText(res_img, "Lost", (px, py-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    target_dir = ok_dir if is_ok else ng_dir
    res_path = os.path.join(target_dir, file_name)
    cv2.imencode('.jpg', res_img)[1].tofile(res_path)
    
    logger.info(f"图片自动归档完成 (任务令: {task_order}, 员工号: {emp_id if emp_id else '无'}): {file_name} -> {target_dir}")