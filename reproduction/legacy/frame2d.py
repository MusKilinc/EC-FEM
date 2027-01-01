import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- ÖNCEKİ MATRİS HESAPLAMA FONKSİYONLARI (DEĞİŞMEDİ) ---

def calculate_beam_frame_stiffness_matrix(E, A, I, L):
    # (Rijitlik matrisi hesaplama fonksiyonu...)
    K_e = np.zeros((6, 6))
    EA_L = (E * A) / L
    coeff_12 = (12 * E * I) / (L**3)
    coeff_6 = (6 * E * I) / (L**2)
    coeff_4 = (4 * E * I) / L
    coeff_2 = (2 * E * I) / L

    K_e[0, 0] = EA_L; K_e[0, 3] = -EA_L
    K_e[3, 0] = -EA_L; K_e[3, 3] = EA_L

    K_e[1, 1] = coeff_12; K_e[1, 2] = coeff_6; K_e[1, 4] = -coeff_12; K_e[1, 5] = coeff_6
    K_e[2, 1] = coeff_6; K_e[2, 2] = coeff_4; K_e[2, 4] = -coeff_6; K_e[2, 5] = coeff_2
    K_e[4, 1] = -coeff_12; K_e[4, 2] = -coeff_6; K_e[4, 4] = coeff_12; K_e[4, 5] = -coeff_6
    K_e[5, 1] = coeff_6; K_e[5, 2] = coeff_2; K_e[5, 4] = -coeff_6; K_e[5, 5] = coeff_4

    return K_e

def calculate_transformation_matrix(angle_deg):
    # (Dönüşüm matrisi hesaplama fonksiyonu...)
    angle_rad = np.deg2rad(angle_deg)
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    R = np.array([
        [c, s, 0],
        [-s, c, 0],
        [0, 0, 1]
    ])
    T = np.zeros((6, 6))
    T[:3, :3] = R
    T[3:, 3:] = R
    return T

def calculate_global_stiffness_matrix(K_e, T):
    # (Global rijitlik matrisi hesaplama fonksiyonu...)
    K_G = T.T @ K_e @ T
    return K_G

def assemble_system_stiffness_matrix(element_data, num_dof):
    # (Sistem rijitliği montaj fonksiyonu...)
    K_system = np.zeros((num_dof, num_dof))
    for K_G, dof_indices in element_data:
        for i in range(6):
            for j in range(6):
                global_row = dof_indices[i]
                global_col = dof_indices[j]
                if global_row < num_dof and global_col < num_dof:
                    K_system[global_row, global_col] += K_G[i, j]
    return K_system

# -----------------------------------------------------------------------------
# YENİ/GELİŞMİŞ FONKSİYON: ÇERÇEVEYİ KESİT YÜKSEKLİĞİ İLE GÖRSELLEŞTİRME
# -----------------------------------------------------------------------------

def plot_frame_with_section(nodes, elements, element_props, section_height=0.3):
    """
    2D çerçeve yapısını eleman kesit yüksekliği (çift çizgi) ile görselleştirir.
    Izgara, eksen çizgileri ve legend kullanılmaz.

    Parametreler:
    nodes (dict): Düğüm numaralarını anahtar, [x, y] koordinatlarını değer olarak içeren sözlük.
    elements (list): Her eleman için [başlangıç_düğüm_no, bitiş_düğüm_no] içeren liste.
    element_props (list): Her eleman için (L, angle_deg) içeren liste.
    section_height (float): Tüm elemanlar için kullanılacak kesit yüksekliği (h).
    """
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Eksen çizgilerini, etiketlerini ve ızgarayı kaldır
    ax.axis('off')
    ax.grid(False)

    # Elemanları çiz
    for i, (start_node_id, end_node_id) in enumerate(elements):
        start_coords = np.array(nodes[start_node_id])
        end_coords = np.array(nodes[end_node_id])
        L, angle_deg = element_props[i]
        angle_rad = np.deg2rad(angle_deg)
        
        # Eleman ekseni yönündeki birim vektör (Eksenel yön)
        e_x = (end_coords - start_coords) / L
        # Eleman eksenine dik birim vektör (Kesit yönü)
        e_y = np.array([-e_x[1], e_x[0]]) # Rotasyon 90 derece
        
        # Kesit yüksekliğinin yarısı
        half_h = section_height / 2.0
        
        # Elemanın 4 köşe koordinatını hesapla (Çift çizgi)
        # 1. Köşe (Başlangıç, üst)
        p1 = start_coords + e_y * half_h
        # 2. Köşe (Başlangıç, alt)
        p2 = start_coords - e_y * half_h
        # 3. Köşe (Bitiş, alt)
        p3 = end_coords - e_y * half_h
        # 4. Köşe (Bitiş, üst)
        p4 = end_coords + e_y * half_h
        
        # Elemanı doldurulmuş bir poligon olarak çiz
        polygon_coords = np.array([p1, p4, p3, p2])
        poly = plt.Polygon(polygon_coords, closed=True, facecolor='lightgray', edgecolor='black', linewidth=1.5)
        ax.add_patch(poly)

        # Eleman numarasını orta noktaya etiketle (İsteğe bağlı, ancak görseli bilgilendirir)
        mid_x = (start_coords[0] + end_coords[0]) / 2
        mid_y = (start_coords[1] + end_coords[1]) / 2
        ax.text(mid_x, mid_y, f'E{i+1}', color='black', fontsize=10, ha='center', va='center', fontweight='bold')

    # Düğümleri çiz (Köşeleri belirtmek için)
    for node_id, coords in nodes.items():
        ax.plot(coords[0], coords[1], 'ko', markersize=6) # Siyah nokta
        ax.text(coords[0] + 0.1, coords[1] + 0.1, f'D{node_id}', color='red', fontsize=10, fontweight='bold')

    ax.set_title('2D Çerçeve Yapısı (Kesit Görünümü)', fontsize=14)
    ax.set_aspect('equal', adjustable='box')
    
    # Çizimin tüm elemanları içerecek şekilde sınırlarını ayarla
    all_x = [coord[0] for coord in nodes.values()]
    all_y = [coord[1] for coord in nodes.values()]
    if all_x and all_y:
        ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
        ax.set_ylim(min(all_y) - 0.5, max(all_y) + 0.5)
        
    plt.show()

def plot_frame_with_section_detailed(nodes, elements, element_props, E_val, A_val, section_height=0.3):
    """
    2D çerçeve yapısını, kesit, koordinatlar ve eleman özellikleri ile detaylı görselleştirir.

    Parametreler:
    nodes (dict): Düğüm numaralarını anahtar, [x, y] koordinatlarını değer olarak içeren sözlük.
    elements (list): Her eleman için [başlangıç_düğüm_no, bitiş_düğüm_no] içeren liste.
    element_props (list): Her eleman için (L, angle_deg) içeren liste.
    E_val (float): Kullanılan Elastisite Modülü.
    A_val (float): Kullanılan Kesit Alanı.
    section_height (float): Elemanlar için kullanılan kesit yüksekliği.
    """
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Eksen çizgilerini, etiketlerini ve ızgarayı kaldır
    ax.axis('off')
    ax.grid(False)
    ax.set_title('2D Çerçeve Giriş Verileri (Kesit Görünümü)', fontsize=14, pad=20)

    # 1. Elemanları Kesit Görünümüyle Çiz
    for i, (start_node_id, end_node_id) in enumerate(elements):
        start_coords = np.array(nodes[start_node_id])
        end_coords = np.array(nodes[end_node_id])
        L, angle_deg = element_props[i]
        
        # Eleman eksenine dik birim vektörü hesaplama (Daha önce yapıldığı gibi)
        e_x = (end_coords - start_coords) / L
        e_y = np.array([-e_x[1], e_x[0]]) 
        half_h = section_height / 2.0
        
        # Elemanın 4 köşe koordinatını hesapla
        p1 = start_coords + e_y * half_h
        p2 = start_coords - e_y * half_h
        p3 = end_coords - e_y * half_h
        p4 = end_coords + e_y * half_h
        
        # Elemanı doldurulmuş bir poligon olarak çiz
        polygon_coords = np.array([p1, p4, p3, p2])
        poly = plt.Polygon(polygon_coords, closed=True, facecolor='lightgray', edgecolor='black', linewidth=1.5)
        ax.add_patch(poly)

        # Eleman numarasını ve özelliklerini etiketle
        mid_x = (start_coords[0] + end_coords[0]) / 2
        mid_y = (start_coords[1] + end_coords[1]) / 2
        
        # Etiket içeriği
        label_text = f'E{i+1}\nL: {L:.1f} m\nE: {E_val/1e9:.0f} GPa\nA: {A_val:.2f} m²'
        
        # Metni elemanın dışına, orta noktaya yerleştir
        # Dikey elemanlar için ofseti ayarla
        if angle_deg == 90 or angle_deg == 270:
            offset_x = 0.5 * e_y[0]
            offset_y = 0.5 * e_y[1]
            ha_align = 'left' if mid_x >= start_coords[0] else 'right'
            va_align = 'center'
        else: # Yatay veya açılı elemanlar için
            offset_x = 0
            offset_y = -0.5  # Elemanın altına yerleştir
            ha_align = 'center'
            va_align = 'top'

        ax.text(mid_x + offset_x, mid_y + offset_y, label_text, 
                color='darkblue', fontsize=9, ha=ha_align, va=va_align, 
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3'))

    # 2. Düğüm Noktalarını ve Koordinatlarını Çiz
    for node_id, coords in nodes.items():
        # Düğüm noktasını çiz
        ax.plot(coords[0], coords[1], 'ko', markersize=6, zorder=5) 
        
        # Düğüm ID'sini etiketle (Üstte)
        ax.text(coords[0], coords[1] + 0.3, f'D{node_id}', color='red', fontsize=11, fontweight='bold', ha='center', va='bottom', zorder=5)
        
        # Koordinatları etiketle (Altta/Yanda)
        coord_text = f'({coords[0]:.1f}, {coords[1]:.1f})'
        
        # Koordinat metnini düğümün altına yerleştir
        ax.text(coords[0], coords[1] - 0.3, coord_text, color='black', fontsize=9, ha='center', va='top', zorder=5)


    ax.set_aspect('equal', adjustable='box')
    
    # Çizim sınırlarını ayarla
    all_x = [coord[0] for coord in nodes.values()]
    all_y = [coord[1] for coord in nodes.values()]
    if all_x and all_y:
        # Boşluk bırakarak eksenleri ayarla
        ax.set_xlim(min(all_x) - 1.0, max(all_x) + 1.0)
        ax.set_ylim(min(all_y) - 1.0, max(all_y) + 1.0)
        
    plt.show()

# -----------------------------------------------------------------------------
# YENİ VERİ YAPILARI: MESNETLER VE YÜKLEMELER
# -----------------------------------------------------------------------------

# Düğüm Koordinatları
nodes = {
    1: [0, 0],   # Düğüm 1
    2: [4, 0],   # Düğüm 2
    3: [4, 3]    # Düğüm 3
}

# Eleman Bağlantıları
elements = [
    [1, 2],  # Eleman 1 (Yatay)
    [2, 3]   # Eleman 2 (Düşey)
]

# Eleman Özellikleri (Uzunluk ve Açı)
L1 = 4.0; Angle1 = 0
L2 = 3.0; Angle2 = 90
element_properties_for_plot = [
    (L1, Angle1), 
    (L2, Angle2)
]

# Malzeme ve Geometri Özellikleri
E_val = 200e9   # Elastisite Modülü (Pa)
A_val = 0.01    # Kesit Alanı (m^2)
SECTION_HEIGHT = 0.3 # metre

# --- MESNET TANIMLARI (Sınır Koşulları) ---
# Hangi düğümde hangi mesnet tipi var.
# fixed: Ankastre (u, v, theta kısıtlı)
# pin: Mafsallı (u, v kısıtlı)
# roller: Kayıcı (sadece v kısıtlı)
supports = {
    1: 'fixed',  # Düğüm 1: Ankastre (x, y, dönme kısıtlı)
    3: 'pin'     # Düğüm 3: Mafsallı (x, y kısıtlı, dönme serbest)
}

# --- YÜKLEMELER (Düğüm Kuvvetleri) ---
# Yüklemeler genellikle Global DOF sırasına göre F vektöründe tanımlanır.
# DOF: [u1, v1, θ1, u2, v2, θ2, u3, v3, θ3]
num_dof = 9
load_vector = np.zeros(num_dof)

# Düğüm 2'ye yükleme (DOF 3, 4, 5)
Fx2_kN = 10.0   # 10 kN sağa
Fy2_kN = -20.0  # 20 kN aşağı
Mz2_kNm = 15.0  # 15 kNm saat yönünün tersine (pozitif)

load_vector[3] = Fx2_kN * 1e3   # Fx @ D2 (N)
load_vector[4] = Fy2_kN * 1e3   # Fy @ D2 (N)
load_vector[5] = Mz2_kNm * 1e3  # Mz @ D2 (Nm)

# -----------------------------------------------------------------------------
# GÜNCELLENMİŞ GÖRSELLEŞTİRME FONKSİYONU
# -----------------------------------------------------------------------------

def plot_frame_with_loads_and_supports(nodes, elements, element_props, E_val, A_val, supports, load_vector, num_dof, section_height=0.3):
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')
    ax.set_title('2D Çerçeve Analizi Giriş Verileri', fontsize=14, pad=20)

    # 1. Elemanları Kesit Görünümüyle Çiz (Önceki Fonksiyonun Eleman Çizim Kısmı)
    for i, (start_node_id, end_node_id) in enumerate(elements):
        # ... (p1, p2, p3, p4 koordinat hesaplamaları)
        start_coords = np.array(nodes[start_node_id])
        end_coords = np.array(nodes[end_node_id])
        L, angle_deg = element_props[i]
        e_x = (end_coords - start_coords) / L
        e_y = np.array([-e_x[1], e_x[0]]) 
        half_h = section_height / 2.0
        p1 = start_coords + e_y * half_h
        p2 = start_coords - e_y * half_h
        p3 = end_coords - e_y * half_h
        p4 = end_coords + e_y * half_h
        
        polygon_coords = np.array([p1, p4, p3, p2])
        poly = plt.Polygon(polygon_coords, closed=True, facecolor='lightgray', edgecolor='black', linewidth=1.5)
        ax.add_patch(poly)

        # Eleman Özelliklerini Etiketle (L, E, A)
        mid_x = (start_coords[0] + end_coords[0]) / 2
        mid_y = (start_coords[1] + end_coords[1]) / 2
        label_text = f'E{i+1}\nL: {L:.1f} m\nE: {E_val/1e9:.0f} GPa\nA: {A_val:.2f} m²'
        
        # Etiket yerleşimi
        offset_y = -0.5  
        ax.text(mid_x, mid_y + offset_y, label_text, color='darkblue', fontsize=9, ha='center', va='top', 
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3'))

    # 2. Düğüm Noktalarını ve Koordinatlarını Çiz
    for node_id, coords in nodes.items():
        # Düğüm ID ve Koordinat Etiketleri
        ax.plot(coords[0], coords[1], 'ko', markersize=6, zorder=5) 
        ax.text(coords[0], coords[1] + 0.3, f'D{node_id}', color='red', fontsize=11, fontweight='bold', ha='center', va='bottom', zorder=5)
        coord_text = f'({coords[0]:.1f}, {coords[1]:.1f})'
        ax.text(coords[0], coords[1] - 0.3, coord_text, color='black', fontsize=9, ha='center', va='top', zorder=5)

    # 3. Mesnetleri Çiz
    for node_id, support_type in supports.items():
        x, y = nodes[node_id]
        size = 0.5
        
        if support_type == 'fixed':
            # Ankastre (Sabit kare)
            ax.add_patch(patches.Rectangle((x - size/2, y - size), size, size, 
                                          facecolor='darkgray', edgecolor='black', clip_on=False, zorder=4))
        elif support_type == 'pin':
            # Mafsallı (Üçgen)
            ax.add_patch(patches.RegularPolygon((x, y - size/2), numVertices=3, radius=size*0.6, 
                                                orientation=np.deg2rad(180), facecolor='darkgray', edgecolor='black', clip_on=False, zorder=4))
            ax.hlines(y - size, x - size/2, x + size/2, color='black', linewidth=2) # Zemin çizgisi

    # 4. Yüklemeleri Çiz (Kuvvetler ve Momentler)
    arrow_scale = 0.5 # Ok uzunluğunu ayarlar
    moment_radius = 0.4
    
    # Global DOF'ları düğümlere eşle
    # [u1, v1, θ1, u2, v2, θ2, u3, v3, θ3]
    dof_to_node = {0: 1, 3: 2, 6: 3} 

    for i in range(0, num_dof, 3):
        node_id = dof_to_node[i]
        x, y = nodes[node_id]
        
        # Yatay Kuvvet (Fx) - DOF i
        Fx = load_vector[i] / 1e3 # kN cinsinden
        if abs(Fx) > 0.1:
            dx = np.sign(Fx) * arrow_scale
            dy = 0
            ax.arrow(x, y, dx, dy, head_width=0.2, head_length=0.2, fc='red', ec='red', linewidth=1.5, zorder=6)
            ax.text(x + dx + 0.1 * np.sign(Fx), y, f'{abs(Fx):.1f} kN', color='red', fontsize=10, ha='center' if np.sign(Fx) > 0 else 'right')
        
        # Düşey Kuvvet (Fy) - DOF i+1
        Fy = load_vector[i+1] / 1e3 # kN cinsinden
        if abs(Fy) > 0.1:
            dx = 0
            dy = np.sign(Fy) * arrow_scale
            ax.arrow(x, y, dx, dy, head_width=0.2, head_length=0.2, fc='red', ec='red', linewidth=1.5, zorder=6)
            ax.text(x, y + dy + 0.1 * np.sign(Fy), f'{abs(Fy):.1f} kN', color='red', fontsize=10, ha='center')
        
        # Moment (Mz) - DOF i+2 (Pozitif Mz saat yönünün tersi)
        Mz = load_vector[i+2] / 1e3 # kNm cinsinden
        if abs(Mz) > 0.1:
            # Moment çizimi (Yay şeklinde ok)
            theta1 = 90 # Başlangıç açısı
            theta2 = theta1 + np.sign(Mz) * 270 # Moment yönüne göre yay uzunluğu
            
            w = patches.Wedge((x, y), moment_radius, theta1, theta2, 
                                width=0.01, color='red', zorder=6)
            ax.add_patch(w)
            
            # Moment değeri etiketi
            ax.text(x + moment_radius + 0.1, y + moment_radius + 0.1, 
                    f'{abs(Mz):.1f} kNm', color='red', fontsize=10)


    ax.set_aspect('equal', adjustable='box')
    
    # Çizim sınırlarını ayarla
    all_x = [coord[0] for coord in nodes.values()]
    all_y = [coord[1] for coord in nodes.values()]
    if all_x and all_y:
        ax.set_xlim(min(all_x) - 1.5, max(all_x) + 1.5)
        ax.set_ylim(min(all_y) - 1.5, max(all_y) + 1.5)
        
    plt.show()

#-------------------------------------------------------------------------------
# UYGULAMA
#-------------------------------------------------------------------------------

print("\n--- Çerçeve Görselleştirmesi (Mesnetler ve Yüklemeler Dahil) ---")
plot_frame_with_loads_and_supports(nodes, elements, element_properties_for_plot, E_val, A_val, supports, load_vector, num_dof, section_height=SECTION_HEIGHT)

# Basitlik ve tamlık için temel veri tanımlarını tekrar yapalım:
num_dof = 9
E_val = 200e9; A_val = 0.01; I_val = 8.33e-5
L1 = 4.0; Angle1 = 0
L2 = 3.0; Angle2 = 90

# DOF: [u1, v1, θ1, u2, v2, θ2, u3, v3, θ3] (0'dan 8'e kadar)
supports = {1: 'fixed', 3: 'pin'}
load_vector = np.zeros(num_dof)
load_vector[3] = 10.0 * 1e3   # Fx @ D2 (10 kN)
load_vector[4] = -20.0 * 1e3  # Fy @ D2 (-20 kN)
load_vector[5] = 15.0 * 1e3   # Mz @ D2 (15 kNm)

# Düğüm ve DOF eşleşmeleri:
dof_map = {
    1: [0, 1, 2],  # D1: u1, v1, θ1
    2: [3, 4, 5],  # D2: u2, v2, θ2
    3: [6, 7, 8]   # D3: u3, v3, θ3
}

# --- YENİ FONKSİYON 1: SINIR KOŞULLARINI BELİRLEME ---

def get_restrained_dofs(supports, dof_map):
    """Mesnetler tarafından kısıtlanan global serbestlik derecelerinin indekslerini bulur."""
    restrained = []
    
    for node_id, support_type in supports.items():
        node_dofs = dof_map[node_id] # [u, v, theta]
        
        if support_type == 'fixed':
            # Ankastre: u, v, theta kısıtlı
            restrained.extend(node_dofs) # Tüm 3 DOF kısıtlı
        elif support_type == 'pin':
            # Mafsallı: u, v kısıtlı
            restrained.extend(node_dofs[:2]) # u ve v (ilk 2 DOF) kısıtlı
        elif support_type == 'roller':
            # Kayıcı: Sadece v kısıtlı
            restrained.append(node_dofs[1]) # Sadece v kısıtlı
            
    # Tekrar edenleri kaldırıp sıralı hale getir (Gerekli olmasa da iyi pratik)
    return sorted(list(set(restrained)))

# --- YENİ FONKSİYON 2: FEM ÇÖZÜCÜ ---

def solve_fem_system(K_system, F_vector, restrained_dofs):
    """
    Kondensasyon, çözümleme ve reaksiyon hesaplama işlemlerini yapar.
    
    K_system (ndarray): Toplam sistem rijitlik matrisi (9x9)
    F_vector (ndarray): Yük vektörü (9x1)
    restrained_dofs (list): Kısıtlanmış DOF indeksleri
    """
    
    # 1. Serbest (Unrestrained) DOF'ları Bulma
    all_dofs = np.arange(K_system.shape[0])
    # Kısıtlı olmayan (serbest) DOF'ları bul
    free_dofs = np.delete(all_dofs, restrained_dofs)
    
    # 2. Kondensasyon (Matris İndirgeme)
    # K_ff: Serbest DOF'lar için rijitlik matrisi (çözülecek kısım)
    K_ff = K_system[np.ix_(free_dofs, free_dofs)]
    # F_f: Serbest DOF'lar için yük vektörü
    F_f = F_vector[free_dofs]
    
    # 3. Bilinmeyen Deplasmanları Çözme (U_f)
    # K_ff * U_f = F_f  ->  U_f = K_ff^-1 * F_f
    try:
        U_f = np.linalg.solve(K_ff, F_f)
    except np.linalg.LinAlgError:
        print("HATA: Rijitlik matrisi tekil (singular) çıktı. Yapısal olarak kararsız olabilir.")
        return None, None
    
    # 4. Toplam Deplasman Vektörünü Oluşturma (U_total)
    # Kısıtlı DOF'ların deplasmanları sıfırdır.
    U_total = np.zeros(K_system.shape[0])
    U_total[free_dofs] = U_f
    
    # 5. Mesnet Reaksiyonlarını Hesaplama (R)
    # Reaksiyonlar (R) = K_rf * U_f
    # K_rf: Kısıtlı satırlar (r) ve serbest sütunlar (f)
    K_rf = K_system[np.ix_(restrained_dofs, all_dofs)]
    # R = K_rf * U_total (Alternatif ve daha genel form)
    R = K_rf @ U_total # Matris çarpımı
    
    return U_total, R

# -----------------------------------------------------------------------------
# UYGULAMA ADIMLARI
# -----------------------------------------------------------------------------

# Adım 0: Rijitlik Matrisini Monte Etme (Önceki adımdan K_system'i tekrar hesaplıyoruz)

# (Bu kısım, önceki yanıttan element_data_list oluşturma ve K_system hesaplamayı içerir)
# Örnek olarak, önceki yanıttan K_system matrisini alalım (Hesaplama karmaşıklığını gizlemek için):
# K_system = assemble_system_stiffness_matrix(element_data_list, num_dof)
# ... K_system hesaplama kodunu buraya eklemeyi unutmayın ...
# Varsayalım ki K_system hesaplanmıştır.

# --- ÖRNEK AMAÇLI K_system YENİDEN HESAPLAMA (Önceki fonksiyonları kullanarak) ---
# Bu kısmı, çalıştırma ortamınızda önceki fonksiyonların tanımlı olması şartıyla ekledim.
element_data_list = []
# Eleman 1 (Yatay Kiriş)
K_e1 = calculate_beam_frame_stiffness_matrix(E_val, A_val, I_val, L1)
T1 = calculate_transformation_matrix(Angle1)
K_G1 = calculate_global_stiffness_matrix(K_e1, T1)
element_data_list.append((K_G1, dof_map[1] + dof_map[2])) # DOF 0..5
# Eleman 2 (Düşey Kolon)
K_e2 = calculate_beam_frame_stiffness_matrix(E_val, A_val, I_val, L2)
T2 = calculate_transformation_matrix(Angle2)
K_G2 = calculate_global_stiffness_matrix(K_e2, T2)
element_data_list.append((K_G2, dof_map[2] + dof_map[3])) # DOF 3..8
K_system = assemble_system_stiffness_matrix(element_data_list, num_dof)
# --- K_system Yeniden Hesaplama Sonu ---


# Adım 1: Kısıtlanmış DOF'ları Bulma
restrained_dofs = get_restrained_dofs(supports, dof_map)
# Mesnetler: D1(fixed) = 0, 1, 2. D3(pin) = 6, 7.
# restrained_dofs = [0, 1, 2, 6, 7] (5 DOF)

# Adım 2 & 3 & 4 & 5: Çözümleme
U_total, R = solve_fem_system(K_system, load_vector, restrained_dofs)

# -----------------------------------------------------------------------------
# SONUÇLARIN GÖSTERİLMESİ
# -----------------------------------------------------------------------------

if U_total is not None and R is not None:
    
    # 1. Deplasman Sonuçları
    print("\n=======================================================")
    print("=== DÜĞÜM DEPLASMANLARI (U) ===")
    print("=======================================================")
    
    # Serbest DOF'ları ve deplasmanlarını listele
    print("{:<5} {:<5} {:<10} {:<15}".format("Düğüm", "DOF", "Tip", "Deplasman"))
    print("-" * 35)

    for i, dof_index in enumerate(np.arange(num_dof)):
        node_id = (dof_index // 3) + 1
        dof_type = ["u (m)", "v (m)", "θ (rad)"][dof_index % 3]
        
        value = U_total[dof_index]
        
        # Sadece serbest olan ve deplasman yapanları detaylı gösterelim
        if dof_index in restrained_dofs:
            print(f"D{node_id:<4} {dof_index:<4} {dof_type:<10} Kısıtlı (0.0000e+00)")
        else:
            print(f"D{node_id:<4} {dof_index:<4} {dof_type:<10} {value:.4e}")

    # 2. Reaksiyon Kuvvetleri Sonuçları
    print("\n=======================================================")
    print("=== MESNET REAKSİYONLARI (R) ===")
    print("=======================================================")
    
    print("{:<5} {:<5} {:<10} {:<15}".format("Düğüm", "DOF", "Tip", "Reaksiyon"))
    print("-" * 35)

    for i, dof_index in enumerate(restrained_dofs):
        node_id = (dof_index // 3) + 1
        dof_type = ["Fx (N)", "Fy (N)", "Mz (Nm)"][dof_index % 3]
        
        # kN ve kNm cinsinden çıktı
        unit = "kNm" if dof_type.endswith("(Nm)") else "kN"
        value = R[i] / 1e3
        
        print(f"D{node_id:<4} {dof_index:<4} {dof_type:<10} {value:.4f} {unit}")


def calculate_beam_frame_mass_matrix(rho, A, L):
    """2D kiriş çerçeve elemanının Tutarlı (Consistent) Kütle Matrisini (yerel) hesaplar."""
    mu_L = rho * A * L / 420.0
    M_e = np.zeros((6, 6))
    
    # Eksenel Kütle (Lumped - u1, u2)
    Lumped_Axial = (rho * A * L) / 2.0
    M_e[0, 0] = Lumped_Axial
    M_e[3, 3] = Lumped_Axial

    # Eğilme Kütle (Consistent - v, theta)
    M_e[1, 1] = 156 * mu_L; M_e[1, 4] = 54 * mu_L; M_e[4, 1] = 54 * mu_L; M_e[4, 4] = 156 * mu_L
    M_e[1, 2] = 22 * L * mu_L; M_e[2, 1] = 22 * L * mu_L; M_e[1, 5] = -13 * L * mu_L; M_e[5, 1] = -13 * L * mu_L
    M_e[4, 2] = 13 * L * mu_L; M_e[2, 4] = 13 * L * mu_L; M_e[4, 5] = -22 * L * mu_L; M_e[5, 4] = -22 * L * mu_L
    M_e[2, 2] = 4 * (L**2) * mu_L; M_e[2, 5] = -3 * (L**2) * mu_L; M_e[5, 2] = -3 * (L**2) * mu_L; M_e[5, 5] = 4 * (L**2) * mu_L
    
    return M_e

# Kütle matrisi montajı için, rijitlik montaj fonksiyonunun aynısı kullanılabilir.
def assemble_system_mass_matrix(element_data, num_dof):
    """Elemanların global kütle matrislerini birleştirerek toplam sistem kütle matrisini oluşturur."""
    M_system = np.zeros((num_dof, num_dof))
    for M_G, dof_indices in element_data:
        for i in range(6):
            for j in range(6):
                global_row = dof_indices[i]
                global_col = dof_indices[j]
                if global_row < num_dof and global_col < num_dof:
                    M_system[global_row, global_col] += M_G[i, j]
    return M_system


# -----------------------------------------------------------------------------
# YENİ FONKSİYON 3: MODAL ANALİZ ÇÖZÜCÜ
# -----------------------------------------------------------------------------

def solve_modal_analysis(K_system, M_system, restrained_dofs):
    """
    Kütle ve Rijitlik matrislerini kullanarak modal analizi çözer.
    
    Dönüş Değeri:
    tuple: (doğal frekanslar [Hz], titreşim modları [Özvektörler])
    """
    
    # 1. Serbest (Unrestrained) DOF'ları Bulma
    all_dofs = np.arange(K_system.shape[0])
    free_dofs = np.delete(all_dofs, restrained_dofs)
    
    # 2. Kondensasyon (Matris İndirgeme)
    K_ff = K_system[np.ix_(free_dofs, free_dofs)]
    M_ff = M_system[np.ix_(free_dofs, free_dofs)]
    
    # 3. Özdeğer Probleminin Çözümü
    # Özdeğerler (eigenvalues, lambdas) ve Özvektörler (eigenvectors, mode shapes)
    # Çözücü np.linalg.eig veya scipy.linalg.eigh (simetrik matrisler için daha hızlı)
    # Burada Numpy kullanıyoruz
    lambdas, modes_ff = np.linalg.eig(np.linalg.inv(M_ff) @ K_ff)
    
    # Özdeğerler küçükten büyüğe sıralanır (Buna göre özvektörler de sıralanmalıdır)
    sort_indices = np.argsort(lambdas)
    lambdas = lambdas[sort_indices]
    modes_ff = modes_ff[:, sort_indices]
    
    # 4. Doğal Frekansları (Hz) Hesaplama
    # w^2 = lambda -> w = sqrt(lambda) (radyan/s)
    angular_freqs = np.sqrt(lambdas)
    # f = w / (2*pi) (Hz)
    natural_freqs_hz = angular_freqs / (2 * np.pi)
    
    # 5. Mod Şekillerini (Özvektörleri) Toplam DOF boyutuna Genişletme
    modes_total = np.zeros((K_system.shape[0], modes_ff.shape[1]))
    modes_total[free_dofs, :] = modes_ff
    
    return natural_freqs_hz, modes_total

# -----------------------------------------------------------------------------
# UYGULAMA
# -----------------------------------------------------------------------------

# --- Veri Tanımlamaları ---
num_dof = 9
E_val = 200e9; A_val = 0.01; I_val = 8.33e-5
rho_val = 7850 # Yoğunluk (kg/m^3)
L1 = 4.0; Angle1 = 0
L2 = 3.0; Angle2 = 90

# DOF: [u1, v1, θ1, u2, v2, θ2, u3, v3, θ3] (0'dan 8'e kadar)
supports = {1: 'fixed', 3: 'pin'}
dof_map = {1: [0, 1, 2], 2: [3, 4, 5], 3: [6, 7, 8]}

# 1. Rijitlik Matrisinin Montajı (K_system)
element_data_K = []
element_data_K.append((calculate_global_stiffness_matrix(calculate_beam_frame_stiffness_matrix(E_val, A_val, I_val, L1), calculate_transformation_matrix(Angle1)), dof_map[1] + dof_map[2]))
element_data_K.append((calculate_global_stiffness_matrix(calculate_beam_frame_stiffness_matrix(E_val, A_val, I_val, L2), calculate_transformation_matrix(Angle2)), dof_map[2] + dof_map[3]))
K_system = assemble_system_stiffness_matrix(element_data_K, num_dof)

# 2. Kütle Matrisinin Montajı (M_system)
element_data_M = []
element_data_M.append((calculate_global_stiffness_matrix(calculate_beam_frame_mass_matrix(rho_val, A_val, L1), calculate_transformation_matrix(Angle1)), dof_map[1] + dof_map[2]))
element_data_M.append((calculate_global_stiffness_matrix(calculate_beam_frame_mass_matrix(rho_val, A_val, L2), calculate_transformation_matrix(Angle2)), dof_map[2] + dof_map[3]))
M_system = assemble_system_mass_matrix(element_data_M, num_dof)

# 3. Kısıtlanmış DOF'ları Belirleme
def get_restrained_dofs(supports, dof_map):
    restrained = []
    for node_id, support_type in supports.items():
        node_dofs = dof_map[node_id]
        if support_type == 'fixed':
            restrained.extend(node_dofs)
        elif support_type == 'pin':
            restrained.extend(node_dofs[:2])
    return sorted(list(set(restrained)))

restrained_dofs = get_restrained_dofs(supports, dof_map)

# 4. Modal Analiz Çözümü
natural_freqs_hz, modes_total = solve_modal_analysis(K_system, M_system, restrained_dofs)

# -----------------------------------------------------------------------------
# SONUÇLARIN GÖSTERİLMESİ
# -----------------------------------------------------------------------------

print("\n=======================================================")
print("=== DİNAMİK ANALİZ: DOĞAL FREKANSLAR ve TİTREŞİM MODLARI ===")
print("=======================================================")

if natural_freqs_hz is not None:
    # 1. Doğal Frekanslar (Hz)
    print("\n## 🔔 Doğal Frekanslar")
    print("-" * 30)
    for i, freq in enumerate(natural_freqs_hz):
        print(f"Mod {i+1}: {freq:.4f} Hz")
    
    # 2. Titreşim Mod Şekilleri (Özvektörler)
    print("\n## 🌊 Titreşim Mod Şekilleri (Özvektörler)")
    print("Not: Özvektörler normalize edilmiştir ve yer değiştirmelerin göreceli şeklini gösterir.")
    print("-" * 50)
    
    # İlk 3 modu göster
    num_modes_to_display = min(3, modes_total.shape[1])
    
    for mode_idx in range(num_modes_to_display):
        print(f"\n--- Mod {mode_idx+1} (f = {natural_freqs_hz[mode_idx]:.4f} Hz) ---")
        
        # Sadece serbest (çözülen) DOF'ları göster
        all_dofs = np.arange(K_system.shape[0])
        free_dofs = np.delete(all_dofs, restrained_dofs)
        
        print("{:<5} {:<5} {:<10} {:<15}".format("Düğüm", "DOF", "Tip", "Deplasman Oranı"))
        print("-" * 35)

        for i in range(modes_total.shape[0]):
            if i in free_dofs:
                node_id = (i // 3) + 1
                dof_type = ["u", "v", "θ"][i % 3]
                value = modes_total[i, mode_idx]
                print(f"D{node_id:<4} {i:<4} {dof_type:<10} {value:.4e}")