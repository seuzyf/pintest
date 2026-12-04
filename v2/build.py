#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PinTest 打包工具
=================

用法示例：
    python build.py                                  # 默认目录模式（onedir，推荐）
    python build.py --onefile                        # 单文件 exe
    python build.py --console                        # 显示控制台（调试）
    python build.py --icon icon.ico                  # 自定义图标
    python build.py --entry main.py                  # 指定入口文件
    python build.py --check                          # 仅检查环境
    python build.py --clean-all                      # 清理 build/dist/spec 后再打包
"""

import os
import sys
import shutil
import subprocess
import argparse
import platform
from pathlib import Path

# ======================= 配置区（可自行修改） =======================
PROJECT_DIR = Path(__file__).parent.resolve()
APP_NAME = "PinTest"

ENTRY_CANDIDATES = [
    "main.py", "app.py", "run.py", "PinTest.py", "pintest.py",
]

REQUIRED_MODULES = [
    "config_manager.py",
    "ng_board.py",
    "ng_records.py",
    "secure_storage.py",
    "camera_manager.py",
    "vision_engine.py",
    "ui_components.py",
    "utils.py",
]

RUNTIME_DEPS = ["cv2", "numpy", "PIL", "tkinter"]

HIDDEN_IMPORTS = [
    "cv2", "cv2.data",
    "numpy", "numpy.core", "numpy._core",
    "PIL", "PIL.Image", "PIL.ImageTk",
    "tkinter", "tkinter.ttk", "tkinter.filedialog",
    "tkinter.messagebox", "tkinter.simpledialog",
]

OPTIONAL_FILES = ["app_config.json", "app_config.dat"]

SDK_DIR_NAME = "Python"
DIST_DIR = PROJECT_DIR / "dist"
BUILD_DIR = PROJECT_DIR / "build"
SPEC_DIR = PROJECT_DIR


# ======================= 工具函数 =======================
def is_windows():
    return platform.system() == "Windows"


def data_sep():
    """PyInstaller 的 --add-data 分隔符在不同平台不同"""
    return ";" if is_windows() else ":"


def find_entry():
    """自动查找入口文件"""
    for name in ENTRY_CANDIDATES:
        p = PROJECT_DIR / name
        if p.exists():
            return p

    # 扫描所有 .py，找包含 class ModernUI 的
    exclude = set(REQUIRED_MODULES) | {"build.py", "setup.py"}
    for p in PROJECT_DIR.glob("*.py"):
        if p.name in exclude or p.name.startswith("_"):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if "class ModernUI" in text or "ModernUI(tk.Tk)" in text:
                return p
        except Exception:
            pass
    return None


def check_pyinstaller():
    try:
        import PyInstaller  # noqa
        return True
    except ImportError:
        return False


def check_module(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def clean_paths(clean_dist=False, clean_spec=False):
    paths = [BUILD_DIR]
    if clean_dist:
        paths.append(DIST_DIR)
    if clean_spec:
        for spec in PROJECT_DIR.glob("*.spec"):
            paths.append(spec)
    for p in paths:
        if p.exists():
            print(f"[INFO] 清理: {p}")
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    p.unlink()
                except Exception:
                    pass


# ======================= 主逻辑 =======================
def run_pyinstaller(entry, onefile, console, icon, upx, no_clean):
    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--name", APP_NAME,
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR),
        "--specpath", str(SPEC_DIR),
    ]

    if not no_clean:
        args.append("--clean")
    if onefile:
        args.append("--onefile")
    if not console:
        args.append("--windowed")
    if icon and Path(icon).exists():
        args += ["--icon", str(icon)]
    if upx and Path(upx).is_dir():
        args += ["--upx-dir", str(upx)]

    for h in HIDDEN_IMPORTS:
        args += ["--hidden-import", h]

    # 收集 cv2 / numpy 全部数据与二进制
    args += ["--collect-all", "cv2"]
    args += ["--collect-submodules", "numpy"]

    # 打包 OPT SDK 目录 → _MEIPASS/Python/
    sdk_dir = PROJECT_DIR / SDK_DIR_NAME
    if sdk_dir.exists():
        args += ["--add-data", f"{sdk_dir}{data_sep()}{SDK_DIR_NAME}"]
    else:
        print(f"[WARN] 未找到 SDK 目录: {sdk_dir}")

    # 打包可选配置（首次生成）
    for name in OPTIONAL_FILES:
        p = PROJECT_DIR / name
        if p.exists():
            args += ["--add-data", f"{p}{data_sep()}."]

    args.append(str(entry))

    print("\n[INFO] PyInstaller 命令:")
    for a in args:
        print("   ", a)
    print()

    result = subprocess.run(args, cwd=str(PROJECT_DIR))
    return result.returncode == 0


def write_readme(out_dir):
    try:
        readme = out_dir / "启动说明.txt"
        readme.write_text(
            "PinTest 检测软件\n"
            "================\n\n"
            "【启动】\n"
            "  双击 PinTest.exe\n\n"
            "【首次启动】\n"
            "  同目录下会自动生成 app_config.json（管理员密码配置）\n"
            "  可通过 NG 看板右上角按钮 → 右键 → 修改管理员密码\n\n"
            "【锁定机制】\n"
            "  同一 SN 连续测试 3 次 NG 后将自动锁定界面（重启后仍保持锁定）\n"
            "  需联系管理员确认不良品并输入管理员密码解锁\n\n"
            "【数据文件】\n"
            "  ng_records.dat  加密的 NG 记录与锁定状态（HMAC 防篡改）\n"
            "  pintest_日期.log  运行日志（已脱敏，不记录密码）\n\n"
            "【故障排查】\n"
            "  - 相机连不上：检查同目录下 Python/ 子目录是否完整\n"
            "  - 缺少 VC 运行库：安装 Microsoft Visual C++ 2015-2022 Redistributable\n"
            "  - 杀毒软件误报：将 PinTest 加入白名单\n",
            encoding="utf-8",
        )
    except Exception as e:
        print(f"[WARN] 写启动说明失败: {e}")


def summary(onefile):
    print("\n" + "=" * 70)
    print("  打包完成！")
    print("=" * 70)

    if onefile:
        exe = DIST_DIR / (f"{APP_NAME}.exe" if is_windows() else APP_NAME)
        print(f"  输出: {exe}")
        if exe.exists():
            size_mb = exe.stat().st_size / 1024 / 1024
            print(f"  大小: {size_mb:.1f} MB")
    else:
        out_dir = DIST_DIR / APP_NAME
        exe = out_dir / (f"{APP_NAME}.exe" if is_windows() else APP_NAME)
        print(f"  输出目录: {out_dir}")
        print(f"  可执行文件: {exe}")
        if out_dir.exists():
            try:
                total = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
                print(f"  总大小: {total / 1024 / 1024:.1f} MB")
            except Exception:
                pass
        if exe.exists():
            print(f"\n  ✔ 可直接双击 {exe.name} 运行")


def main():
    parser = argparse.ArgumentParser(
        description="PinTest 打包工具（基于 PyInstaller）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  python build.py               # 目录模式(推荐)\n"
               "  python build.py --onefile     # 单文件 exe\n"
               "  python build.py --check       # 仅检查环境\n",
    )
    parser.add_argument("--entry", help="入口文件（默认自动查找）")
    parser.add_argument("--onefile", action="store_true",
                        help="打包为单个 exe（启动略慢，SDK 会解压到临时目录）")
    parser.add_argument("--console", action="store_true",
                        help="显示控制台窗口（调试打包时使用）")
    parser.add_argument("--icon", help="图标文件 .ico 路径")
    parser.add_argument("--upx", help="UPX 工具目录（用于压缩 exe）")
    parser.add_argument("--no-clean", action="store_true",
                        help="保留旧的 PyInstaller build 缓存")
    parser.add_argument("--clean-all", action="store_true",
                        help="清理 build/dist/spec 后重新打包")
    parser.add_argument("--check", action="store_true",
                        help="仅检查环境，不执行打包")
    args = parser.parse_args()

    print("=" * 70)
    print("  PinTest 打包工具")
    print(f"  平台: {platform.system()} {platform.machine()} | Python: {sys.version.split()[0]}")
    print("=" * 70)

    # 1. 检查 PyInstaller
    if not check_pyinstaller():
        print("[ERR] 未安装 PyInstaller，请先执行：")
        print("      pip install pyinstaller")
        return 1
    print("[OK] PyInstaller 已安装")

    # 2. 检查运行时依赖
    miss_deps = [m for m in RUNTIME_DEPS if not check_module(m)]
    if miss_deps:
        print(f"[ERR] 缺少依赖模块: {miss_deps}")
        print("      请执行： pip install opencv-python numpy pillow")
        return 1
    print(f"[OK] 依赖模块齐全: {', '.join(RUNTIME_DEPS)}")

    # 3. 检查入口文件
    entry = Path(args.entry).resolve() if args.entry else find_entry()
    if not entry or not entry.exists():
        print("[ERR] 未找到入口文件")
        print("      请用 --entry 指定，例如： python build.py --entry main.py")
        print(f"\n      当前目录下 .py 文件:")
        for p in sorted(PROJECT_DIR.glob("*.py")):
            print(f"        - {p.name}")
        return 1
    if " " in entry.name:
        print(f"[WARN] 入口文件名包含空格: {entry.name}（建议重命名）")
    print(f"[OK] 入口文件: {entry.name}")

    # 4. 检查必需模块
    missing = [m for m in REQUIRED_MODULES if not (PROJECT_DIR / m).exists()]
    if missing:
        print(f"[ERR] 缺少必需模块: {missing}")
        print("      请将它们与 build.py 放在同一目录：")
        for m in REQUIRED_MODULES:
            print(f"        - {m}")
        return 1
    print(f"[OK] 业务模块齐全 ({len(REQUIRED_MODULES)} 个)")

    # 5. 检查 SDK 目录
    sdk_dir = PROJECT_DIR / SDK_DIR_NAME
    if sdk_dir.exists():
        n_files = sum(1 for _ in sdk_dir.rglob("*") if _.is_file())
        print(f"[OK] SDK 目录: {sdk_dir.name}/  ({n_files} 个文件)")
        # 检查核心 DLL
        dll_count = len(list(sdk_dir.glob("*.dll")))
        print(f"       其中 DLL: {dll_count} 个")
    else:
        print(f"[WARN] 未找到 SDK 目录: {sdk_dir}")
        print("       如相机无法工作，请补齐该目录后再打包")

    # --check 模式到此退出
    if args.check:
        print("\n[OK] 环境检查通过（--check 模式不执行打包）")
        return 0

    # 6. 清理
    if args.clean_all:
        clean_paths(clean_dist=True, clean_spec=True)
    elif not args.no_clean:
        clean_paths(clean_dist=False, clean_spec=False)

    # 7. 自动图标
    icon = args.icon
    if not icon:
        for c in ["icon.ico", "app.ico", "logo.ico", "favicon.ico"]:
            p = PROJECT_DIR / c
            if p.exists():
                icon = str(p)
                print(f"[INFO] 自动使用图标: {c}")
                break

    # 8. 打包
    print("\n" + "=" * 70)
    print("  开始打包...")
    print("=" * 70)
    ok = run_pyinstaller(
        entry=entry,
        onefile=args.onefile,
        console=args.console,
        icon=icon,
        upx=args.upx,
        no_clean=args.no_clean,
    )

    if not ok:
        print("\n[ERR] PyInstaller 返回失败，请检查上方日志")
        return 1

    # 9. 输出说明
    if not args.onefile:
        out_dir = DIST_DIR / APP_NAME
        if out_dir.exists():
            write_readme(out_dir)

    summary(args.onefile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
