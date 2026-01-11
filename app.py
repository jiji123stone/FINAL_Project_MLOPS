# app.py
import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO  # Assure-toi d'avoir YOLOv12 installé via pip install ultralytics

# Charger le modèle une seule fois
model = YOLO("best.pt")  # ton modèle YOLOv12

# Fonction pour déterminer la gravité selon la position et la taille du nid-de-poule
def obtenir_gravite_avec_position(area, y_centre, frame_height):
    """
    Exemple simple : 
    - Faible : petit et haut
    - Moyen : moyen
    - Haut : grand et bas
    """
    if area < 500 and y_centre < frame_height/2:
        return "Faible"
    elif area < 1500:
        return "Moyen"
    else:
        return "pathole"

# Fonction pour dessiner les boîtes et la gravité
def dessiner_boites_et_gravite(frame, boxes):
    for box in boxes:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        y_centre = (y1 + y2) / 2
        height = frame.shape[0]
        severity = obtenir_gravite_avec_position(area, y_centre, height)

        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.putText(frame, severity, (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
    return frame

# Fonction principale pour détecter les nids-de-poule
def detecteur_de_potholes(input_media):
    if input_media is None:
        return None, None

    # Cas vidéo
    if input_media.lower().endswith((".mp4", ".avi", ".mov")):
        cap = cv2.VideoCapture(input_media)
        if not cap.isOpened():
            raise ValueError(f"Erreur lors de l'ouverture du fichier vidéo : {input_media}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        output_video_path = "output_detected.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Détection YOLO
            results = model.predict(frame, conf=0.4, classes=[0], verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes else []

            # Dessiner les boîtes et la gravité
            frame = dessiner_boites_et_gravite(frame, boxes)
            out.write(frame)

        cap.release()
        out.release()
        return input_media, output_video_path

    # Cas image
    else:
        img = cv2.imread(input_media)
        if img is None:
            return None, None

        results = model.predict(img, conf=0.4, classes=[0], verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes else []

        img = dessiner_boites_et_gravite(img, boxes)
        output_image_path = "output_detected.jpg"
        cv2.imwrite(output_image_path, img)
        return input_media, output_image_path

# Interface Gradio
with gr.Blocks() as iface:
    gr.Markdown("## 🛣️ Détection et estimation de la gravité des nids-de-poule avec YOLOv12")

    with gr.Row():
        with gr.Column():
            input_file = gr.File(label="Téléverser une image ou une vidéo")
            input_preview = gr.Image(label="Aperçu de l'entrée", interactive=False)
        with gr.Column():
            output_image_preview = gr.Image(label="Image détectée en sortie", interactive=False, visible=False)
            output_video_preview = gr.Video(label="Vidéo détectée en sortie", interactive=False, visible=False)
            output_download = gr.File(label="Télécharger la sortie", interactive=True)

    def process_and_display(input_media):
        if input_media is None:
            return None, gr.update(visible=False), gr.update(visible=False), None

        input_path, output_path = detecteur_de_potholes(input_media.name)

        if output_path.lower().endswith((".mp4", ".avi", ".mov")):
            return input_path, gr.update(value=None, visible=False), gr.update(value=output_path, visible=True), output_path
        else:
            return input_path, gr.update(value=output_path, visible=True), gr.update(value=None, visible=False), output_path

    input_file.change(
        fn=process_and_display,
        inputs=input_file,
        outputs=[input_preview, output_image_preview, output_video_preview, output_download]
    )

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0")


#http://127.0.0.1:7860/