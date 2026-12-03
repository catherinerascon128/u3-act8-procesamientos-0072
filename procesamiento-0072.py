import cv2
import numpy as np
import math

# catherine eileen huerta rascon NC = 0072
# =========================================================================
# CARGA DE CLASIFICADORES EN CASCADA DE LA GUÍA (De relajado a estricto)
# =========================================================================
clasificadores_rostro = [
    ("default", cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')),
    ("alt", cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')),
    ("alt2", cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')),
    ("alt_tree", cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt_tree.xml'))
]

eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
eyes_cascade_glasses = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

def detectar_rostro_cascada(imagen_gris):
    """Prueba los 4 clasificadores de rostro de la guía en orden hasta encontrar uno."""
    for nombre, clf in clasificadores_rostro:
        rostros = clf.detectMultiScale(imagen_gris, scaleFactor=1.1, minNeighbors=5)
        if len(rostros) > 0:
            return rostros, nombre
    return (), "ninguno"

nombre_archivo = "frida kalo.jpg"
base = nombre_archivo.split(".")[0]

print(f"\n{'='*65}")
print(f"[0072] PREPROCESAMIENTO FACIAL COMPLETO (GUÍA MEDIUM): {nombre_archivo}")
print(f"{'='*65}")

# =========================================================================
# 1. CARGA DE IMÁGENES (Color y aislamiento de canales Azul, Verde y Rojo)
# =========================================================================
img_color = cv2.imread(nombre_archivo, cv2.IMREAD_COLOR)
if img_color is None:
    print(f"[0072] ERROR: No se encontró el archivo '{nombre_archivo}' en la carpeta.")
else:
    print(f"[0072] 1a. Carga a color -> Dimensiones (alto, ancho, canales): {img_color.shape}")
    cv2.imshow(f"0072 - 1a. Original ({nombre_archivo})", img_color)
    cv2.waitKey(0)

    # 1b. Aislamiento del canal AZUL (índice 0 en BGR)
    canal_azul = np.zeros_like(img_color)
    canal_azul[:, :, 0] = img_color[:, :, 0]

    cv2.imwrite(f"{base}_1b_canal_azul.jpg", canal_azul)
    print(f"[0072] 1b. Canal azul aislado -> Guardado como {base}_1b_canal_azul.jpg")
    cv2.imshow(f"0072 - 1b. Canal Azul ({nombre_archivo})", canal_azul)
    cv2.waitKey(0)

    # 1c. Aislamiento del canal VERDE (índice 1 en BGR)
    canal_verde = np.zeros_like(img_color)
    canal_verde[:, :, 1] = img_color[:, :, 1]

    cv2.imwrite(f"{base}_1c_canal_verde.jpg", canal_verde)
    print(f"[0072] 1c. Canal verde aislado -> Guardado como {base}_1c_canal_verde.jpg")
    cv2.imshow(f"0072 - 1c. Canal Verde ({nombre_archivo})", canal_verde)
    cv2.waitKey(0)

    # 1d. Aislamiento del canal ROJO (índice 2 en BGR)
    canal_rojo = np.zeros_like(img_color)
    canal_rojo[:, :, 2] = img_color[:, :, 2]

    cv2.imwrite(f"{base}_1d_canal_rojo.jpg", canal_rojo)
    print(f"[0072] 1d. Canal rojo aislado -> Guardado como {base}_1d_canal_rojo.jpg")
    cv2.imshow(f"0072 - 1d. Canal Rojo ({nombre_archivo})", canal_rojo)
    cv2.waitKey(0)

    # =========================================================================
    # 2. VERSIÓN EN ESCALA DE GRISES
    # =========================================================================
    img_gray = cv2.imread(nombre_archivo, cv2.IMREAD_GRAYSCALE)
    print(f"[0072] 2. Escala de grises -> Dimensiones (1 canal): {img_gray.shape}")
    cv2.imwrite(f"{base}_2_gris.jpg", img_gray)
    cv2.imshow(f"0072 - 2. Escala de Grises ({nombre_archivo})", img_gray)
    cv2.waitKey(0)

    # =========================================================================
    # 3. DETECCIÓN DE ROSTRO Y OJOS (Los 4 clasificadores + respaldo gafas)
    # =========================================================================
    img_deteccion = img_color.copy()
    faces_detected, clf_usado = detectar_rostro_cascada(img_gray)
    print(f"[0072] 3. Detección -> Rostros: {len(faces_detected)} (Clasificador usado: {clf_usado})")

    angulo = 0.0
    if len(faces_detected) > 0:
        (x, y, w, h) = faces_detected[0]
        # Rectángulo verde (0, 255, 0) alrededor del rostro
        cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Reducir búsqueda de ojos al 60% superior del rostro
        roi_gray = img_gray[y:y + int(h * 0.6), x:x + w]
        eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

        if len(eyes) < 2:
            eyes_glasses = eyes_cascade_glasses.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
            if len(eyes_glasses) >= len(eyes):
                eyes = eyes_glasses

        # Quedarse con los 2 ojos principales (mayor área)
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        print(f"[0072]    Ojos detectados: {len(eyes)}")

        centros_ojos = []
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
            centros_ojos.append((x + ex + ew // 2, y + ey + eh // 2))

        if len(centros_ojos) == 2:
            centros_ojos.sort(key=lambda punto: punto[0])
            ojo_izq, ojo_der = centros_ojos[0], centros_ojos[1]
            cv2.line(img_deteccion, ojo_izq, ojo_der, (0, 255, 255), 2)

            dy = ojo_der[1] - ojo_izq[1]
            dx = ojo_der[0] - ojo_izq[0]
            angulo = math.degrees(math.atan2(dy, dx))
            print(f"[0072]    Ángulo entre ojos: {angulo:.2f}°")
    else:
        print(f"[0072]    Aviso: Ningún clasificador detectó rostro humano.")

    cv2.imwrite(f"{base}_3_deteccion.jpg", img_deteccion)
    cv2.imshow(f"0072 - 3. Deteccion ({nombre_archivo})", img_deteccion)
    cv2.waitKey(0)

    # =========================================================================
    # 4. ENDEREZAR UNA IMAGEN (Rotación afín en 2 pasos)
    # =========================================================================
    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    print(f"[0072] 4. Enderezado -> Rotación aplicada: {angulo:.2f}°")
    cv2.imwrite(f"{base}_4_enderezada.jpg", img_rotated)
    cv2.imshow(f"0072 - 4. Enderezada ({angulo:.2f} grados)", img_rotated)
    cv2.waitKey(0)

    # =========================================================================
    # 5. VISUALIZACIÓN DOBLE RECUADRO VERDE + RECORTE DE LA CARA
    # =========================================================================
    img_rotated_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    faces_rotated, _ = detectar_rostro_cascada(img_rotated_gray)

    if len(faces_rotated) > 0:
        (x, y, w, h) = faces_rotated[0]
        
        # Padding p proporcional al tamaño del rostro (aprox. 15% del ancho)
        p = int(w * 0.15)
        y1 = max(0, y - p + 1)
        y2 = min(rows, y + h + p)
        x1 = max(0, x - p + 1)
        x2 = min(cols, x + w + p)

        # Imagen comparativa con LOS DOS RECTÁNGULOS VERDES
        img_doble_recuadro = img_rotated.copy()
        cv2.rectangle(img_doble_recuadro, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.rectangle(img_doble_recuadro, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imwrite(f"{base}_5a_comparacion_recorte.jpg", img_doble_recuadro)
        cv2.imshow(f"0072 - 5a. Doble Recuadro Verde ({nombre_archivo})", img_doble_recuadro)
        cv2.waitKey(0)

        # Ejecutar el recorte final usando el rectángulo exterior (con padding)
        img_crop = img_rotated[y1:y2, x1:x2]
        print(f"[0072] 5. Recorte -> Doble recuadro guardado y cara recortada con padding p={p}: {img_crop.shape}")
    else:
        img_crop = img_rotated.copy()
        print(f"[0072] 5. Recorte -> Sin rostro detectado tras rotar, se conserva completa.")

    cv2.imwrite(f"{base}_5b_recorte_final.jpg", img_crop)
    cv2.imshow(f"0072 - 5b. Recorte Final ({nombre_archivo})", img_crop)
    cv2.waitKey(0)

    # =========================================================================
    # 6. REDIMENSIONAMIENTO DE IMÁGENES (INTER_AREA, INTER_LINEAR, INTER_CUBIC)
    # =========================================================================
    tamano_objetivo = (300, 300)
    alto_actual, ancho_actual = img_crop.shape[:2]

    if ancho_actual > tamano_objetivo[0] or alto_actual > tamano_objetivo[1]:
        img_resized = cv2.resize(img_crop, tamano_objetivo, interpolation=cv2.INTER_AREA)
        metodo_usado = "INTER_AREA (reducción recomendada)"
    else:
        img_resized = cv2.resize(img_crop, tamano_objetivo, interpolation=cv2.INTER_LINEAR)
        img_resized_cubic = cv2.resize(img_crop, tamano_objetivo, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f"{base}_6b_redimensionada_cubic.jpg", img_resized_cubic)
        metodo_usado = "INTER_LINEAR y INTER_CUBIC (ampliación)"

    print(f"[0072] 6. Redimensionamiento -> {img_resized.shape} usando {metodo_usado}")
    cv2.imwrite(f"{base}_6_redimensionada.jpg", img_resized)
    cv2.imshow(f"0072 - 6. Redimensionada 300x300 ({nombre_archivo})", img_resized)
    cv2.waitKey(0)

    # =========================================================================
    # 7. NORMALIZACIÓN (Visual Min-Max, Estadística por canal y Transfer Learning)
    # =========================================================================
    norm_img = np.zeros((300, 300))
    norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(f"{base}_7_normalizada_visual.jpg", norm_img)
    cv2.imshow(f"0072 - 7. Normalizada Visual ({nombre_archivo})", norm_img)
    cv2.waitKey(0)

    # Normalización estadística por canal (Media 0, Desviación estándar 1)
    img_float = img_resized.astype(np.float32)
    media_canal = np.mean(img_float, axis=(0, 1))
    std_canal = np.std(img_float, axis=(0, 1))
    img_nn_std = (img_float - media_canal) / (std_canal + 1e-7)

    # Normalización para Transfer Learning (ImageNet)
    img_rgb_01 = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_nn_transfer = (img_rgb_01 - imagenet_mean) / imagenet_std

    print(f"[0072] 7. Normalización completa:")
    print(f"       - Visual Min-Max guardada en: {base}_7_normalizada_visual.jpg")
    print(f"       - Tensor Propio (Media 0, Std 1) -> Shape: {img_nn_std.shape} | Media: {np.round(np.mean(img_nn_std, axis=(0, 1)), 4)}")
    print(f"       - Tensor Transfer Learning (ImageNet) -> Shape: {img_nn_transfer.shape} | Rango: [{img_nn_transfer.min():.2f}, {img_nn_transfer.max():.2f}]")

    cv2.destroyAllWindows()

print(f"\n[0072] Proceso finalizado exitosamente para {nombre_archivo}.")
print("catherine rascon = 0072")