import os
import cv2
import random
import argparse

def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', dest='db', choices=['reinterhand', 'h2o'], default='reinterhand',
                    help='Database to visualize.')
    parser.add_argument('--anns-file', '-a', dest='anns_file', required=False,
                        help='Ground truth annotations file.')
    parser.add_argument('--results-file', '-r', dest='results_file', required=False,
                    help='Results file for test mode.')
    parser.add_argument('--images-dir', '-i', dest='images_dir', required=True,
                        help='Root directory where images are located.')
    parser.add_argument('--output-dir', '-o', dest='output_dir', required=True,
                        help='Output directory to save visualized images.')
    parser.add_argument('--mode', '-m', dest='mode', choices=['train', 'test'], required=True,
                        help='Mode to visualize.')
    parser.add_argument('--n', dest='n', type=int, default=10,
                        help='Number of images to visualize (default: 10)')
    
    args = parser.parse_args()
    db = args.db
    anns_file = args.anns_file
    results_file = args.results_file
    images_dir = args.images_dir
    output_dir = args.output_dir
    mode = args.mode
    n = args.n
    return db, anns_file, results_file, images_dir, output_dir, mode, n

def plot_hand_landmarks(img, 
                     landmarks, 
                     points_color = (255, 0, 0), 
                     lines_color_right_hand= (0, 0, 255), 
                     lines_color_left_hand=(0, 255, 0)):
    conexiones_der = [
        (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
        (1,2), (2,3), (3,4),
        (5,6), (6,7), (7,8),
        (9,10), (10,11), (11,12),
        (13,14), (14,15), (15,16),
        (17,18), (18,19), (19,20)
    ]

    for (i, j) in conexiones_der:
        cv2.line(img,
                (int(landmarks[i][0]), int(landmarks[i][1])),
                (int(landmarks[j][0]), int(landmarks[j][1])),
                color=lines_color_right_hand, 
                thickness=2)

    conexiones_izq = [(i+21, j+21) for (i, j) in conexiones_der]

    for (i, j) in conexiones_izq:
        cv2.line(img,
                (int(landmarks[i][0]), int(landmarks[i][1])),
                (int(landmarks[j][0]), int(landmarks[j][1])),
                color=lines_color_left_hand,
                thickness=2)

    for (x, y) in landmarks:
        cv2.circle(img, (int(x), int(y)), 
                   radius=3, color=points_color, thickness=-1)


def visualize_train(anns_file, images_dir, output_dir, n):
    os.makedirs(output_dir, exist_ok=True)

    with open(anns_file, 'r', encoding='utf-8') as f:
        lineas = f.readlines()[1:] # First line is @;reinterhand
        selected_lines = random.sample(lineas, n)

        for linea in selected_lines:
            parts = linea.strip().split(';')
            ruta = parts[0]
            imagen_path = os.path.join(images_dir, ruta)
            imagen = cv2.imread(imagen_path)
    
            landmarks = []
            for i in range(1, len(parts), 2):
                x = float(parts[i])
                y = float(parts[i+1])
                landmarks.append((x, y))   
            
            plot_hand_landmarks(imagen, landmarks)
            output_path = os.path.join(output_dir, ruta.replace('/', '_'))
            cv2.imwrite(output_path, imagen)


def visualize_test(results_file, output_dir, n, db):
    os.makedirs(output_dir, exist_ok=True)

    with open(results_file, 'r', encoding='utf-8') as f:
        lineas = f.readlines()
        selected_lines = random.sample(lineas, n)
        #selected_lines = [l for l in lineas if 'm--20221215--0949--RNS217--pilot--ProjectGoliathScript--Hands--two-hands/Mugsy_cameras/envmap_per_frame/images/401465/133394.png' in l]
        #selected_lines = [l for l in lineas if 'subject4_ego/o2/4/cam4/rgb/000182.png' in l]
        
        for linea in selected_lines:
            parts = linea.strip().split(';')
            
            prefixes = {
                'reinterhand': '/home/jgarzas/TFG_V2/images_framework/data/reinterhand/',
                'h2o': '/home/jgarzas/TFG_V2/images_framework/data/h2o/'
            }
            prefix = prefixes[db]

            absolute_path = parts[1]
            relative_path = parts[1].replace(prefix, '')
            img = cv2.imread(absolute_path)

            real_landmarks = [(float(parts[10 + i*5]), 
                               float(parts[11 + i*5])) for i in range(42)]
            pred_lanmarks = [(float(parts[224 + i*5]), 
                              float(parts[225 + i*5])) for i in range(42)]

            plot_hand_landmarks(img, real_landmarks)
            plot_hand_landmarks(img, pred_lanmarks, lines_color_right_hand=(255, 0, 255), lines_color_left_hand=(255, 0, 255), points_color=(255, 0, 255))

            output_path = os.path.join(output_dir, relative_path.replace('/', '_'))
            cv2.imwrite(output_path, img)



def main():
    db, anns_file, results_file, images_dir, output_dir, mode, n = parse_options()

    print(f"Visualizing in mode: {mode}")
    if mode == 'train':
        visualize_train(anns_file, images_dir, output_dir, n)
    elif mode == 'test':
        visualize_test(results_file, output_dir, n, db)

    print(f"Images loaded in: {output_dir}")

if __name__ == '__main__':
    main()