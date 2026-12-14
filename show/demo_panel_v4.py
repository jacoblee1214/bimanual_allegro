"""Operator console for the camera, both Allegro hands and the audience pose."""
import codecs
import math
import os
import pty
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from PyQt5 import QtCore, QtGui, QtWidgets as W
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("left", "right")
QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


class Console(W.QWidget):
    def __init__(self):
        super().__init__()
        self.proc = self.rviz = self.context = None
        self.closing = False
        self.setWindowTitle("Allegro · 양손 시연")
        self.resize(940, 860)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(10)
        title = W.QLabel("양손 텔레오퍼레이션")
        title.setStyleSheet("font-size:26px; font-weight:600")
        layout.addWidget(title)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        self.pose, self.mode = W.QComboBox(), W.QComboBox()
        self.pose.addItem("관객 정면 · 팔 고정", "audience")
        self.pose.addItem("양팔·양손 추종 (손목 회전 45°)", "wrist")
        self.mode.addItem("녹화 리허설", "replay")
        self.mode.addItem("카메라 + 가상 로봇", "sim")
        self.mode.addItem("실물 로봇", "real")
        self.start, self.stop, self.view = (W.QPushButton(s) for s in ("시작", "시연 종료", "3D 보기"))
        for widget in (self.pose, self.mode, self.start, self.stop, self.view):
            controls.addWidget(widget)
        self.start.setObjectName("primary")
        self.stop.setObjectName("stop")
        self.start.clicked.connect(lambda: self.begin())
        self.stop.clicked.connect(self.end)
        self.view.clicked.connect(self.open_view)
        self.picture = W.QLabel("시작을 누르면 손 추적 영상이 표시됩니다")
        self.picture.setAlignment(QtCore.Qt.AlignCenter)
        self.picture.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.picture.setMinimumHeight(140)
        self.picture.setStyleSheet("background:#101923; color:white; font-size:18px")
        layout.addWidget(self.picture, 4)
        self.status = W.QLabel("대기")
        layout.addWidget(self.status)
        row = W.QHBoxLayout()
        layout.addLayout(row)
        self.tracking, self.angles = {}, {}
        for side, label in zip(SIDES, ("왼손", "오른손")):
            box = W.QGroupBox(label)
            col = W.QVBoxLayout(box)
            self.tracking[side] = W.QLabel("추적 대기")
            self.angles[side] = W.QLabel("관절 피드백 대기")
            col.addWidget(self.tracking[side])
            col.addWidget(self.angles[side])
            row.addWidget(box)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("장비 점검과 실행 기록")
        self.log.document().setMaximumBlockCount(180)
        self.log.setMaximumHeight(135)
        layout.addWidget(self.log)
        actions = W.QHBoxLayout()
        self.home = W.QPushButton("관객 초기 자세로 이동")
        self.home.clicked.connect(lambda: self.begin("home_audience" if self.pose.currentData() == "audience" else "home"))
        self.mode.currentIndexChanged.connect(lambda: self.controls(self.proc is not None))
        self.pose.currentIndexChanged.connect(lambda: self.controls(self.proc is not None))
        self.submit = W.QPushButton("현장 승인 대기")
        self.submit.setAutoDefault(False)
        self.submit.clicked.connect(self.send)
        self.manual = W.QPushButton("사용설명서")
        self.manual.clicked.connect(self.show_manual)
        for button in (self.home, self.submit, self.manual):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)
        self.controls(False)

    def controls(self, active):
        for w in (self.pose, self.mode, self.start):
            w.setEnabled(not active)
        self.stop.setEnabled(active)
        self.view.setEnabled(active and getattr(self, "profile", None) not in ("home", "home_audience"))
        self.home.setText("관객 초기 자세로 이동" if self.pose.currentData() == "audience" else "양팔 초기 자세 복귀")
        self.home.setEnabled(not active and self.mode.currentData() == "real")
        self.submit.setVisible(active and self.mode.currentData() == "real")

    def feedback(self, side, msg):
        joints = {name.removeprefix("ah_"): value for name, value in zip(msg.name, msg.position)}
        keys = [f"joint{i}2" for i in range(5)]
        if all(k in joints and math.isfinite(joints[k]) for k in keys):
            values = tuple(joints.get(f"joint{i}{j}", math.nan) for i in range(5) for j in range(4))
            changed, last = self.feedback_history.get(side, (0, ()))
            if values != last:
                self.feedback_history[side] = time.monotonic(), values
            self.joints[side] = time.monotonic(), "   ".join(
                f"{finger} {math.degrees(joints[k]):.0f}°" for finger, k in zip(("엄지", "검지", "중지", "약지", "소지"), keys))

    def show_manual(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("양손 시연 사용설명서")
        layout = W.QVBoxLayout(dialog)
        text = W.QTextBrowser()
        text.setMarkdown((ROOT / "docs/17_show_operator_v3.md").read_text())
        layout.addWidget(text)
        dialog.resize(740, 620)
        dialog.show()

    def begin(self, action=None):
        mode = self.mode.currentData()
        self.env = {**os.environ, "ROS_DOMAIN_ID": "42" if mode == "real" else "77"}
        self.seen, self.joints, self.frame = {}, {}, None
        self.targets, self.feedback_history = {}, {}
        self.last_image = 0
        self.stopping = self.had_image = False
        self.log.clear()
        self.profile = action or self.pose.currentData()
        self.context = Context()
        rclpy.init(context=self.context, domain_id=int(self.env["ROS_DOMAIN_ID"]))
        self.node = rclpy.create_node("show_panel", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.node.create_subscription(Image, "/demo/image", self.receive_image, QOS)
        for side in SIDES:
            self.node.create_subscription(Float32MultiArray, f"/{side}/allegro/vision/world_landmarks",
                                          lambda m, s=side: self.seen.update({s: time.monotonic()}) if len(m.data) == 63 else None, QOS)
            self.node.create_subscription(Float64MultiArray, f"/{side}/allegro_hand_position_controller/commands",
                                          lambda m, s=side: self.targets.update({s: tuple(m.data)}), QOS)
            self.node.create_subscription(JointState, f"/{side}/allegro/joint_states_urdf",
                                          lambda m, s=side: self.feedback(s, m), QOS)
        self.master, slave = pty.openpty()
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            self.proc = subprocess.Popen([str(ROOT / "tools/run_demo_panel_v4.sh"), self.profile, mode],
                                         stdin=slave, stdout=slave, stderr=slave, cwd=ROOT,
                                         start_new_session=True, env=self.env)
        finally:
            os.close(slave)
        os.set_blocking(self.master, False)
        self.controls(True)
        self.pending = None
        self.submit.setText("실물 점검 중")
        self.submit.setEnabled(False)
        self.status.setText(
            "관객 초기 자세 점검 중" if self.profile == "home_audience"
            else "초기 자세 점검 중" if self.profile == "home"
            else f"{self.mode.currentText()} · {self.pose.currentText()} · 시작 중"
        )
        self.picture.setText("영상 수신 대기")

    def receive_image(self, msg):
        if msg.encoding == "bgr8":
            self.frame = QtGui.QImage(bytes(msg.data), msg.width, msg.height, msg.step, QtGui.QImage.Format_BGR888).copy()
            if self.mode.currentData() == "real" and self.pose.currentData() == "audience":
                # The upstream banner describes simulated arm topics after physical staging.
                self.frame = self.frame.copy(0, 34, msg.width, msg.height - 34)
            self.last_image = time.monotonic()
            self.had_image = True

    def open_view(self):
        if self.rviz and self.rviz.poll() is None:
            return
        cfg = "audience.rviz" if self.pose.currentData() == "audience" else "demo_big.rviz"
        self.rviz = subprocess.Popen(["rviz2", "-d", str(ROOT / "config" / cfg)], env=self.env,
                                     start_new_session=True)

    def send(self):
        if self.proc and self.proc.poll() is None and not self.stopping and self.pending:
            value, self.pending = self.pending, None
            self.submit.setEnabled(False)
            self.submit.setText("처리 중")
            os.write(self.master, (value + "\n").encode())

    def end(self):
        if self.proc and self.proc.poll() is None:
            self.stopping = True
            self.stop.setEnabled(False)
            self.submit.setEnabled(False)
            self.status.setText("시연 종료 중")
            os.killpg(self.proc.pid, signal.SIGINT)

    def tick(self):
        if not self.proc:
            return
        try:
            data = os.read(self.master, 65536)
            if data:
                self.log.moveCursor(QtGui.QTextCursor.End)
                self.log.insertPlainText(self.decoder.decode(data).replace("\r", ""))
                self.log.ensureCursorVisible()
                tail = self.log.toPlainText().splitlines()[-1:]
                prompt = re.search(r"Type '(raise left|raise right|release hands|yes|home)'[^\n]*:\s*$", tail[0]) if tail else None
                if prompt and not self.stopping and self.mode.currentData() == "real":
                    self.pending = prompt.group(1)
                    label = {"release hands": "손 단독 드라이버 종료 후 추종 준비", "raise left": "왼팔 올리기", "raise right": "오른팔 올리기",
                             "home": "관객 초기 자세로 이동" if self.profile == "home_audience" else "양팔 HOME으로 이동",
                             "yes": "양손 추종 시작" if self.profile == "audience" else "양팔·양손 추종 시작"}[self.pending]
                    cursor = self.log.textCursor()
                    cursor.movePosition(QtGui.QTextCursor.End)
                    cursor.select(QtGui.QTextCursor.LineUnderCursor)
                    cursor.insertText(f"동작을 확인한 뒤 아래 [{label}] 버튼을 누르세요.")
                    self.submit.setText(label)
                    self.status.setText(f"현장 승인 대기 · {label}")
                    self.submit.setEnabled(True)
        except (BlockingIOError, OSError):
            pass
        for _ in range(12):
            self.executor.spin_once(timeout_sec=0)
        now = time.monotonic()
        if self.frame is not None:
            self.picture.setPixmap(QtGui.QPixmap.fromImage(self.frame).scaled(
                self.picture.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
            self.frame = None
        if now - self.last_image > 1:
            self.picture.setText("영상 수신 대기" if not self.had_image else "영상 끊김")
        elif not self.stopping:
            self.status.setText(f"{self.mode.currentText()}   ·   {self.pose.currentText()}   ·   영상 수신 중")
        for side in SIDES:
            tracked = now - self.seen.get(side, 0) < 0.5
            self.tracking[side].setText("손 인식 중" if tracked else "손 인식 대기")
            self.tracking[side].setStyleSheet("color:#196a42" if tracked else "color:#985415")
            stamp, angles = self.joints.get(side, (0, ""))
            changed, values = self.feedback_history.get(side, (now, ()))
            target = self.targets.get(side, ())
            stalled = (now - changed > 1.5 and len(target) == len(values) == 20
                       and any(abs(a-b) > 0.35 for a,b in zip(target, values)))
            self.angles[side].setText("관절 피드백 정체 · 시연 종료 후 점검" if stalled and now - stamp < 0.6
                                      else angles if now - stamp < 0.6 else "관절 피드백 대기")
        code = self.proc.poll()
        if code is not None:
            if self.rviz and self.rviz.poll() is None:
                self.rviz.terminate()
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.shutdown()
            os.close(self.master)
            self.proc = None
            self.controls(False)
            if self.closing:
                self.close()
            state = "시연 종료" if self.stopping or (code == 0 and self.had_image) else f"실행 확인 필요 (종료 코드 {code})"
            if self.profile == "home" and code == 0 and not self.stopping:
                state = "양팔 HOME 도착 확인"
            elif self.profile == "home_audience" and code == 0 and not self.stopping:
                state = "양팔 관객 초기 자세 도착 확인"
            self.status.setText(state)
            self.picture.setText(state)
            for side in SIDES:
                self.tracking[side].setText("대기")
                self.angles[side].setText("관절 피드백 대기")

    def closeEvent(self, event):
        if self.proc:
            self.closing = True
            self.end()
            event.ignore()
        else:
            event.accept()


if __name__ == "__main__":
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color: #203442; }
        QGroupBox { background: #f4f7f7; border: 1px solid #c6d5d7; border-radius: 6px;
                    margin-top: 12px; padding: 12px 4px 4px; font-weight: bold; }
        QGroupBox::title { subcontrol-origin: margin; left: 12px; }
        QComboBox, QPushButton, QLineEdit { padding: 6px 10px; }
        QPushButton#primary:enabled { background: #17625f; color: white; border-radius: 4px; }
        QPushButton#stop:enabled { background: #893a2e; color: white; border-radius: 4px; }
        QPlainTextEdit { background: #172832; color: #d7e8eb; font-size: 13px; }
    """)
    app.setFont(QtGui.QFont("Noto Sans CJK KR", 12))
    window = Console()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    signal.signal(signal.SIGTERM, lambda *_: window.close())
    window.show()
    if "--prepare-home" in sys.argv or "--real-panel" in sys.argv:
        window.mode.setCurrentIndex(window.mode.findData("real"))
        window.pose.setCurrentIndex(window.pose.findData("wrist"))
        if "--prepare-home" in sys.argv:
            QtCore.QTimer.singleShot(0, window.home.click)
    elif "--prepare-real" in sys.argv:
        window.mode.setCurrentIndex(window.mode.findData("real"))
        QtCore.QTimer.singleShot(0, window.begin)
    sys.exit(app.exec_())
