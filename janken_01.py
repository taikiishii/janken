# janken_with_camera.py

import cv2
import mediapipe as mp
import random
import time
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import csv
import joblib
from sklearn.neighbors import KNeighborsClassifier

# --- 定数定義 ---
# ゲームの状態
STATE_WAITING = "WAITING"
STATE_JANKEN = "JANKEN"
STATE_RESULT = "RESULT"

# 実行モード
MODE_JANKEN = "JANKEN"
MODE_LEARNING = "LEARNING"

# 手の形
HAND_ROCK = "グー"
HAND_SCISSORS = "チョキ"
HAND_PAPER = "パー"
HAND_UNKNOWN = "不明"
HAND_SIGNS = [HAND_ROCK, HAND_SCISSORS, HAND_PAPER]

# 日本語フォントのパス (ご自身の環境に合わせて変更してください)
FONT_PATH = "C:/Windows/Fonts/meiryo.ttc"

# 学習データとモデルのファイルパス
DATA_FILE = 'hand_gestures.csv'
MODEL_FILE = 'janken_model.pkl'

# ラベル定義 (IDと名前の対応)
LABELS = {0: HAND_ROCK, 1: HAND_SCISSORS, 2: HAND_PAPER}
LABEL_IDS = {v: k for k, v in LABELS.items()}

# --- 関数定義 (変更なし) ---

def calculate_distance(p1, p2):
    """2つのランドマーク間のユークリッド距離を計算する関数"""
    return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5

def extract_features(hand_landmarks):
    """ランドマークから正規化された特徴量を抽出する関数"""
    landmarks = hand_landmarks.landmark
    wrist = landmarks[mp.solutions.hands.HandLandmark.WRIST]
    ref_point = landmarks[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_MCP]
    reference_distance = calculate_distance(wrist, ref_point)
    if reference_distance == 0:
        reference_distance = 1

    features = []
    for lm in landmarks:
        relative_x = lm.x - wrist.x
        relative_y = lm.y - wrist.y
        features.append(relative_x / reference_distance)
        features.append(relative_y / reference_distance)
    return features

def log_data(label_id, features):
    """収集したデータをCSVファイルに追記する関数"""
    with open(DATA_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([label_id] + features)

def train_model():
    """CSVデータからモデルを学習し、ファイルに保存する関数"""
    try:
        data = np.loadtxt(DATA_FILE, delimiter=',', dtype=np.float32)
        X = data[:, 1:]
        y = data[:, 0]
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X, y)
        joblib.dump(model, MODEL_FILE)
        print(f"モデルを {MODEL_FILE} に保存しました。")
        return model
    except Exception as e:
        print(f"学習中にエラーが発生しました: {e}")
        return None

def determine_winner(player_hand, computer_hand):
    """プレイヤーとコンピュータの手から勝敗を判定する関数"""
    if player_hand == HAND_UNKNOWN:
        return "負け" # 手が認識できなかった場合は負け
    if player_hand == computer_hand:
        return "あいこ"
    elif (player_hand == HAND_ROCK and computer_hand == HAND_SCISSORS) or \
         (player_hand == HAND_SCISSORS and computer_hand == HAND_PAPER) or \
         (player_hand == HAND_PAPER and computer_hand == HAND_ROCK):
        return "勝ち"
    else:
        return "負け"

def put_text_japanese(img, text, point, font_size, color):
    """画像に日本語を描画する関数"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except IOError:
        font = ImageFont.load_default()
    draw.text(point, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def overlay_image(background, overlay, x, y):
    """
    背景画像に画像をオーバーレイする関数（透過対応）

    Args:
        background (numpy.ndarray): 背景画像 (BGR)
        overlay (numpy.ndarray): オーバーレイ画像 (BGRA)
        x (int): オーバーレイ画像の左上のx座標
        y (int): オーバーレイ画像の左上のy座標

    Returns:
        numpy.ndarray: 合成後の画像
    """
    bg_h, bg_w = background.shape[:2]
    ov_h, ov_w = overlay.shape[:2]

    # ROI (Region of Interest) の範囲を計算し、画面外にはみ出さないようにクリップ
    top, left = y, x
    bottom, right = min(y + ov_h, bg_h), min(x + ov_w, bg_w)

    # ROIの実際の高さと幅
    roi_h = bottom - top
    roi_w = right - left

    # ROIが画面外なら何もしない
    if roi_h <= 0 or roi_w <= 0:
        return background

    roi = background[top:bottom, left:right]
    overlay_clipped = overlay[0:roi_h, 0:roi_w]

    if overlay_clipped.shape[2] == 4:
        mask = overlay_clipped[:, :, 3:] / 255.0
        roi[:] = roi * (1.0 - mask) + overlay_clipped[:, :, :3] * mask
    else:
        roi[:] = overlay_clipped[:, :, :3]

    return background

def main():
    # --- 初期設定 (変更なし) ---
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("エラー: カメラを開けません。")
        return
    model = None
    try:
        model = joblib.load(MODEL_FILE)
        print(f"{MODEL_FILE} を読み込みました。")
    except FileNotFoundError:
        print(f"{MODEL_FILE} が見つかりません。学習モードでモデルを作成してください。")

    # --- コンピュータの手の画像読み込み ---
    computer_hand_images = {}
    # 手の名前とファイル名のマッピング
    hand_image_files = {
        HAND_ROCK: "rock.png",
        HAND_SCISSORS: "scissors.png",
        HAND_PAPER: "paper.png",
    }
    try:
        img_size = (150, 150) # 表示する画像のサイズ
        for hand_name, filename in hand_image_files.items():
            # ファイル名は "rock.png", "scissors.png", "paper.png" を使用
            file_path = f"images/{filename}"
            img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"画像ファイルが見つかりません: {file_path}")
            # 画像をリサイズ
            img_resized = cv2.resize(img, img_size)
            computer_hand_images[hand_name] = img_resized
        print("コンピュータの手の画像を読み込みました。")
    except Exception as e:
        print(f"画像の読み込み中にエラーが発生しました: {e}")
        print("画像なしで続行します。")
        computer_hand_images = {} # エラー時は空の辞書にする

    mode = MODE_JANKEN
    game_state = STATE_WAITING
    current_player_hand = HAND_UNKNOWN
    
    # じゃんけん対戦用の変数を追加
    player_hand_locked = HAND_UNKNOWN  # 勝負の瞬間の手を保存
    computer_hand = HAND_UNKNOWN
    result = ""
    janken_start_time = 0
    result_display_time = 0
    rock_detection_start_time = 0 # グーを検出し始めた時間

    # 学習モード用の変数を追加
    last_log_time = 0
    log_interval = 0.3 # 0.3秒に1回データを記録
    data_counts = {label_id: 0 for label_id in LABELS.keys()}
    notification_text = ""
    notification_time = 0

    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'): break

        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # --- 手の検出と特徴量抽出 ---
        current_features = None # 現在フレームの特徴量を保持
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                features = extract_features(hand_landmarks)
                current_features = features # 特徴量を保持
                if mode == MODE_JANKEN and model:
                    try:
                        predicted_id = model.predict([features])[0]
                        current_player_hand = LABELS.get(int(predicted_id), HAND_UNKNOWN)
                    except Exception:
                        current_player_hand = HAND_UNKNOWN
        else:
            current_player_hand = HAND_UNKNOWN
        
        # --- モード切替 ---
        if key == ord('l'):
            mode = MODE_LEARNING
            # 学習モードに入った時に既存のデータ件数をカウント
            try:
                data = np.loadtxt(DATA_FILE, delimiter=',', dtype=np.float32)
                # 各ラベルのデータ数をカウント
                for label_id in LABELS.keys():
                    data_counts[label_id] = int(np.sum(data[:, 0] == label_id))
            except (FileNotFoundError, ValueError):
                # ファイルがない、または空の場合は0で初期化
                data_counts = {label_id: 0 for label_id in LABELS.keys()}
            print("学習モードに切り替えました。")
        elif key == ord('j'):
            mode = MODE_JANKEN
            game_state = STATE_WAITING # じゃんけんモードに戻ったら待機状態に
            print("じゃんけんモードに切り替えました。")

        if mode == MODE_JANKEN:
            if not model:
                image = put_text_japanese(image, "モデルがありません。'l'キーで学習モードへ", (50, 80), 30, (0, 0, 255))
            
            # 1. 待機状態 (STATE_WAITING)
            elif game_state == STATE_WAITING:
                image = put_text_japanese(image, "グーを1秒間だして勝負！", (100, 70), 35, (255, 0, 0))

                # グーを検出しているかチェック
                if current_player_hand == HAND_ROCK:
                    if rock_detection_start_time == 0:
                        # グーを検出し始めた時間を記録
                        rock_detection_start_time = time.time()

                    # グーを出し続けている時間をプログレスバーで表示
                    rock_duration = time.time() - rock_detection_start_time
                    progress = min(rock_duration / 1.0, 1.0) # 1.0秒を100%とする
                    progress_bar_width = int(400 * progress)
                    cv2.rectangle(image, (120, 115), (120 + 400, 140), (100, 100, 100), -1)
                    cv2.rectangle(image, (120, 115), (120 + progress_bar_width, 140), (0, 255, 0), -1)

                    # グーを1秒以上出し続けているかチェック
                    if rock_duration >= 1.0:
                        game_state = STATE_JANKEN
                        janken_start_time = time.time()
                        rock_detection_start_time = 0 # リセット
                else:
                    # グー以外の手が出されたらタイマーをリセット
                    rock_detection_start_time = 0
                    
            # 2. じゃんけん実行中 (STATE_JANKEN)
            elif game_state == STATE_JANKEN:
                elapsed_time = time.time() - janken_start_time
                if elapsed_time < 1.5:
                    image = put_text_japanese(image, "最初はグー...", (100, 150), 50, (255, 255, 0))
                elif elapsed_time < 2.5:
                    image = put_text_japanese(image, "じゃんけん...", (100, 150), 50, (0, 255, 255))
                elif elapsed_time < 3.0:
                    image = put_text_japanese(image, "ポン！", (200, 150), 80, (0, 0, 255))
                else:
                    # 3秒経過したら結果を判定
                    player_hand_locked = current_player_hand
                    computer_hand = random.choice(HAND_SIGNS)
                    result = determine_winner(player_hand_locked, computer_hand)
                    game_state = STATE_RESULT
                    result_display_time = time.time()

            # 3. 結果表示 (STATE_RESULT)
            elif game_state == STATE_RESULT:
                # 勝敗結果を色付きで表示
                result_color = (0, 255, 0) # あいこは緑
                if result == "勝ち": result_color = (0, 0, 255) # 勝ちは赤
                elif result == "負け": result_color = (255, 0, 0) # 負けは青
                image = put_text_japanese(image, result, (200, 150), 100, result_color)

                # コンピュータの手の画像を表示
                if computer_hand in computer_hand_images:
                    comp_img = computer_hand_images[computer_hand]
                    # 画面の右上に表示
                    img_h, img_w = image.shape[:2]
                    ov_h, ov_w = comp_img.shape[:2]
                    x_pos = img_w - ov_w - 10 # 10pxの余白
                    y_pos = 10 # 10pxの余白
                    image = overlay_image(image, comp_img, x_pos, y_pos)
                else: # 画像がない場合はテキストで表示
                    image = put_text_japanese(image, f"コンピュータ: {computer_hand}", (10, 430), 30, (255, 255, 255))
                
                # 3秒経ったら待機状態に戻る
                if time.time() - result_display_time > 3.0:
                    game_state = STATE_WAITING

        elif mode == MODE_LEARNING:
            image = put_text_japanese(image, "[学習モード]", (10, 70), 30, (0, 255, 255))
            
            # 操作方法とデータ数を表示
            y_offset = 110
            image = put_text_japanese(image, "キーを長押ししてデータを記録:", (10, y_offset), 20, (255, 255, 255))
            image = put_text_japanese(image, f"[g] {HAND_ROCK}: {data_counts.get(LABEL_IDS[HAND_ROCK], 0)}件", (20, y_offset + 30), 20, (255, 255, 255))
            image = put_text_japanese(image, f"[c] {HAND_SCISSORS}: {data_counts.get(LABEL_IDS[HAND_SCISSORS], 0)}件", (20, y_offset + 60), 20, (255, 255, 255))
            image = put_text_japanese(image, f"[p] {HAND_PAPER}: {data_counts.get(LABEL_IDS[HAND_PAPER], 0)}件", (20, y_offset + 90), 20, (255, 255, 255))
            image = put_text_japanese(image, "[t]キーでモデルを学習", (10, y_offset + 130), 20, (0, 255, 255))

            # データ収集キーの処理
            collect_label_id = None
            if key == ord('g'): collect_label_id = LABEL_IDS[HAND_ROCK]
            elif key == ord('c'): collect_label_id = LABEL_IDS[HAND_SCISSORS]
            elif key == ord('p'): collect_label_id = LABEL_IDS[HAND_PAPER]

            if collect_label_id is not None and current_features:
                # 一定間隔でデータを記録
                current_time = time.time()
                if current_time - last_log_time > log_interval:
                    log_data(collect_label_id, current_features)
                    data_counts[collect_label_id] += 1
                    last_log_time = current_time
                    print(f"{LABELS[collect_label_id]}のデータを記録しました。合計: {data_counts[collect_label_id]}件")
            
            # モデル学習キーの処理
            if key == ord('t'):
                print("モデルの学習を開始します...")
                new_model = train_model()
                if new_model:
                    model = new_model # 学習したモデルを現在のモデルとして設定
                    notification_text, notification_time = "学習完了！", time.time()
                else:
                    notification_text, notification_time = "学習失敗...", time.time()

        # 現在認識している手を表示
        display_hand = player_hand_locked if game_state == STATE_RESULT else current_player_hand
        image = put_text_japanese(image, f"あなた: {display_hand}", (10, 30), 30, (255, 255, 255))
        
        # 操作方法を画面下部に表示
        h, w = image.shape[:2]
        mode_text = "モード切替: [l] 学習, [j] じゃんけん"
        quit_text = "終了: [q]"
        image = put_text_japanese(image, mode_text, (10, h - 45), 20, (255, 255, 255))
        image = put_text_japanese(image, quit_text, (10, h - 25), 20, (255, 255, 255))

        # 学習完了/失敗メッセージを2秒間表示
        if time.time() - notification_time < 2.0:
            color = (0, 255, 0) if "完了" in notification_text else (0, 0, 255)
            image = put_text_japanese(image, notification_text, (150, 250), 50, color)

        cv2.imshow('Janken with Camera', image)

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()