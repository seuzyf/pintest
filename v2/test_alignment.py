"""
合成数据回归测试：Mark对齐矫正 / 找边 / 批量检测（无需相机与GUI）
运行: python3 test_alignment.py
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_engine import VisionEngine

PARAMS = {"thresh_min": 80, "thresh_max": 255, "area_min": 10, "edge_min_len": 20}
FRAME_BOX = (280, 180, 340, 240)      # 基准框（产品四周留20px余量）
PIN_BOX = (345, 245, 235, 35)         # Pin区（完全位于产品内部）
MARK_BOXES = [(305, 205, 40, 40), (550, 350, 40, 40)]
TEST_ROIS = [(280, 180, 340, 240, "1")]
PARTIAL_ROIS = [(280, 180, 120, 80, "1")]   # 只框住产品一角的畸形待测区
W, H = 800, 600


def build_standard_image():
    img = np.full((H, W, 3), 245, np.uint8)                       # 亮背景
    cv2.rectangle(img, (300, 200), (600, 400), (40, 40, 40), -1)  # 深色产品
    for (x, y) in [(350, 250), (450, 250), (550, 250)]:           # 亮色Pin
        cv2.rectangle(img, (x, y), (x + 20, y + 20), (200, 200, 200), -1)
    for (mx, my) in [(305, 205), (550, 350)]:                     # Mark(白底黑十字,画在产品上)
        cv2.rectangle(img, (mx, my), (mx + 40, my + 40), (230, 230, 230), -1)
        cv2.rectangle(img, (mx + 16, my + 4), (mx + 24, my + 36), (10, 10, 10), -1)
        cv2.rectangle(img, (mx + 4, my + 16), (mx + 36, my + 24), (10, 10, 10), -1)
    return img


def all_pass(res):
    return (len(res) == 1 and res[0]['type'] == 'product'
            and all(p['status'] == 'pass' for p in res[0]['pins']))


def old_local_only_match(engine, frame, exp_pct=20):
    """复现旧算法: 仅在原位置±exp_pct%窗口内匹配(单个失败即整体失败)"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    exp = exp_pct / 100.0
    for mark in engine.marks:
        tpl = mark['img_cv2']
        if len(tpl.shape) == 3:
            tpl = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        mx, my, mw, mh = mark['box']
        ew, eh = int(mw * exp), int(mh * exp)
        sx, sy = max(0, mx - ew), max(0, my - eh)
        ex = min(frame.shape[1], mx + mw + ew)
        ey = min(frame.shape[0], my + mh + eh)
        roi = gray[sy:ey, sx:ex]
        if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
            return False
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, _ = cv2.minMaxLoc(res)
        if mv < 0.7:
            return False
    return True


def main():
    passed = 0
    failed = 0

    def check(name, cond, extra=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name} {extra}")

    img = build_standard_image()
    all_boxes = {'frame_1': [FRAME_BOX], 'pin_1': [PIN_BOX], 'frame_2': [], 'pin_2': []}
    engine = VisionEngine()
    msg = engine.process_all_templates(img, all_boxes, PARAMS)
    print(f"模板生成: {msg}")
    check("模板生成包含T1", "T1: 3 Pins" in msg, msg)

    t1 = engine.templates['1']
    check("pin_vectors=3且含vec/size", t1 and len(t1['pin_vectors']) == 3
          and all('vec' in v and 'size' in v for v in t1['pin_vectors']))
    check("ref_frame_center=(450,300)", t1 and tuple(t1['ref_frame_center']) == (450, 300), str(t1 and t1['ref_frame_center']))
    check("frame_sizes=[(298,198)]", t1 and t1.get('frame_sizes') == [(298, 198)], str(t1 and t1.get('frame_sizes')))
    check("user_frame_boxes保留", t1 and t1.get('user_frame_boxes') == [FRAME_BOX])

    pr = engine.preview_results
    check("preview结构(dashed_lines/pins/metal_box)",
          len(pr) == 1 and len(pr[0]['res']['pins']) == 3
          and len(pr[0]['res']['dashed_lines']) == 4 and pr[0]['res'].get('metal_box'))

    # ---- Mark录入 + JSON安全 ----
    engine.set_marks(img, MARK_BOXES)
    check("set_marks生成2个Mark", len(engine.marks) == 2)
    check("templates['marks']可JSON序列化", len(json.dumps(engine.templates)) > 0)

    # ---- 重新生成模板时Mark保留(修复: 旧版会被重置) ----
    engine.process_all_templates(img, all_boxes, PARAMS)
    check("重新生成模板保留marks", 'marks' in engine.templates and len(engine.templates['marks']) == 2)
    engine.set_marks(img, MARK_BOXES)  # 恢复引擎内Mark(img_cv2)

    # ---- 找边: 正常ROI (高斯模糊使边界内缩1px, 属确定性行为) ----
    edge = engine._find_edges_scanline(img[180:420, 280:620], 80, 20)
    check("正常ROI找到基准边", edge is not None and edge == (21, 21, 298, 198), str(edge))

    # ---- 找边: 空白ROI必须返回None(旧版返回整框冒充基准边) ----
    blank = np.full((100, 100, 3), 245, np.uint8)
    check("空白ROI返回None", engine._find_edges_scanline(blank, 80, 20) is None)

    # ---- 检测: 标准图(无位移) ----
    res = engine.detect_batch_process(img, TEST_ROIS, dist_thresh=50, pixel_size=5)
    check("标准图检测通过", all_pass(res), str(res))

    # ---- 检测: 平移(45,-30)未矫正应失败 ----
    M_t = np.float32([[1, 0, 45], [0, 1, -30]])
    shifted = cv2.warpAffine(img, M_t, (W, H), borderValue=(245, 245, 245))
    res0 = engine.detect_batch_process(shifted, TEST_ROIS, dist_thresh=50, pixel_size=5)
    check("平移未矫正检测失败",
          len(res0) == 1 and (res0[0]['type'] != 'product'
                              or any(p['status'] != 'pass' for p in res0[0]['pins'])), str(res0))

    # ---- 畸形待测区(只框住一角): 尺寸校验应拒绝, 不再用垃圾边框计算 ----
    res_p = engine.detect_batch_process(img, PARTIAL_ROIS, dist_thresh=50, pixel_size=5)
    check("残缺基准边判为frame_fail", len(res_p) == 1 and res_p[0]['type'] == 'frame_fail', str(res_p))

    # ---- 旧算法复现: 大偏差下局部匹配失败 ----
    check("复现旧Bug: 旧局部匹配失败", old_local_only_match(engine, shifted) is False)

    # ---- 新算法: match_marks两阶段匹配成功且偏移正确 ----
    ok, (dx, dy) = engine.match_marks(shifted, 20)
    check("新match_marks匹配成功", ok)
    check("偏移量≈(45,-30)", ok and abs(dx - 45) <= 2 and abs(dy + 30) <= 2, f"dx={dx},dy={dy}")

    # ---- estimate_alignment: 纯平移 ----
    ok_a, M_a, info_a = engine.estimate_alignment(shifted, 20)
    M_expect = np.float32([[1, 0, -45], [0, 1, 30]])
    check("平移对齐M正确", ok_a and M_a is not None and np.allclose(M_a, M_expect, atol=1.5), str(M_a))
    if ok_a:
        aligned = cv2.warpAffine(shifted, M_a, (W, H), borderValue=(245, 245, 245))
        res1 = engine.detect_batch_process(aligned, TEST_ROIS, dist_thresh=50, pixel_size=5)
        check("平移矫正后检测通过", all_pass(res1), str(res1))
    else:
        check("平移矫正后检测通过", False, "estimate_alignment失败")

    # ---- estimate_alignment: 旋转3°+平移(20,15) ----
    R = cv2.getRotationMatrix2D((400, 300), 3.0, 1.0)
    R[0, 2] += 20
    R[1, 2] += 15
    rotated = cv2.warpAffine(img, R, (W, H), borderValue=(245, 245, 245))
    ok_r, M_r, info_r = engine.estimate_alignment(rotated, 20)
    check("旋转帧Mark匹配成功", ok_r and info_r['n'] >= 2, str(info_r))
    check("估计角度≈3°", ok_r and abs(abs(info_r.get('angle', 0)) - 3.0) <= 1.5, str(info_r))
    if ok_r:
        aligned_r = cv2.warpAffine(rotated, M_r, (W, H), borderValue=(245, 245, 245))
        res2 = engine.detect_batch_process(aligned_r, TEST_ROIS, dist_thresh=50, pixel_size=5)
        check("旋转矫正后检测通过", all_pass(res2), str(res2))
    else:
        check("旋转矫正后检测通过", False, "estimate_alignment失败")

    # ---- 完全找不到Mark: 返回失败(触发中止路径, 不再静默继续) ----
    blank_frame = np.full((H, W, 3), 245, np.uint8)
    ok_b, M_b, _ = engine.estimate_alignment(blank_frame, 20)
    check("空白帧Mark匹配失败", ok_b is False and M_b is None)

    # ---- 保存/加载模板 roundtrip(含Mark); 保存后本会话立即可用(修复img_cv2缺失崩溃) ----
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "tmpl.json")
        engine.save_template(path, img, MARK_BOXES)
        check("保存后本会话marks含img_cv2", len(engine.marks) == 2
              and all(m.get('img_cv2') is not None for m in engine.marks))
        ok_s, off_s = engine.match_marks(shifted, 20)
        check("保存后立即可匹配", ok_s and abs(off_s[0] - 45) <= 2 and abs(off_s[1] + 30) <= 2, str(off_s))

        engine2 = VisionEngine()
        ok_l, msg_l = engine2.load_template_file(path)
        check("模板文件加载成功", ok_l, msg_l)
        check("加载后Mark=2且有img_cv2", len(engine2.marks) == 2
              and engine2.marks[0].get('img_cv2') is not None)
        ok_l2, off_l2 = engine2.match_marks(shifted, 20)
        check("加载后仍能匹配平移帧", ok_l2 and abs(off_l2[0] - 45) <= 2 and abs(off_l2[1] + 30) <= 2, str(off_l2))
        res_l = engine2.detect_batch_process(img, TEST_ROIS, dist_thresh=50, pixel_size=5)
        check("加载后模板可检测", all_pass(res_l), str(res_l))

    print(f"\n结果: {passed} 通过, {failed} 失败")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
