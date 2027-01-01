import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.integrate import fixed_quad
import pandas as pd

# ==========================================
# 1. SINIF: DEĞİŞKEN KESİTLİ ELEMAN (EXACT-HYBRID)
# ==========================================
class VariableBeamElement:
    def __init__(self, E, I_expr, A_expr, L, rho):
        self.E = E
        self.I_expr = I_expr # Sympy ifadesi
        self.A_expr = A_expr # Sympy ifadesi
        self.L = float(L)
        self.rho = float(rho)
        self.z = sp.symbols('z')
        
    def calculate_matrices(self):
        """
        Rijitlik Matrisi (K): Diferansiyel denklemden tam çözüm (Exact).
        Kütle Matrisi (M): Şekil fonksiyonları üzerinden sayısal integral (Consistent).
        """
        z = self.z
        L_val = self.L
        
        # 1. Şekil Fonksiyonlarının Türetilmesi (Shape Functions)
        # EI(z) * y'' = M(z)
        # Diferansiyel denklem: (EI y'')'' = 0  => EI y'' = C1*z + C2
        
        # Payda: E * I(z)
        EI_expr = sp.nsimplify(self.E) * sp.nsimplify(self.I_expr)
        
        # İntegraller: int(z/EI) ve int(1/EI)
        # Sembolik integral alıyoruz (Hız için 'term' bazlı)
        term1 = -z / EI_expr
        term2 = 1 / EI_expr
        
        int1 = sp.integrate(term1, z)
        int2 = sp.integrate(term2, z)
        
        # Dönme (Slope) Q = -int(M/EI) = - (C1*int1 + C2*int2) + C3
        Q1, Q2 = -int1, -int2
        
        # Çökme (Disp) Y = int(Q) = C1*int(Q1) + C2*int(Q2) + C3*z + C4
        Y1 = sp.integrate(Q1, z)
        Y2 = sp.integrate(Q2, z)
        Y3 = z
        
        # Sınır Şartları Matrisi (M_sys * C = I)
        # C katsayılarını bulmak için sınır şartlarını uyguluyoruz.
        def ev(func, loc):
            # Complex çıkarsa reel kısmını al (float hatasını önlemek için)
            val = func.subs(z, loc).evalf()
            return float(sp.re(val))

        # [v(0), theta(0), v(L), theta(L)]
        M_sys = np.array([
            [ev(Y1,0), ev(Y2,0), ev(Y3,0), 1.0], # v(0)
            [ev(Q1,0), ev(Q2,0), 1.0, 0.0],      # theta(0)
            [ev(Y1,L_val), ev(Y2,L_val), ev(Y3,L_val), 1.0], # v(L)
            [ev(Q1,L_val), ev(Q2,L_val), 1.0, 0.0]           # theta(L)
        ])
        
        try:
            # Sınır şartları matrisinin tersi bize C katsayılarını verir
            C_inv = np.linalg.inv(M_sys)
        except np.linalg.LinAlgError:
            print("Hata: Sınır şartları matrisi tekil (Singular).")
            return np.zeros((4,4)), np.zeros((4,4))

        # --- RİJİTLİK MATRİSİ (K) ---
        # Uç kuvvetleri C sabitlerinden bulunur.
        # F = T = -C1, M = -C1*z - C2 (İşaret kabullerine dikkat edilerek)
        K = np.zeros((4,4))
        for i in range(4):
            c = C_inv[:, i] # i. Serbestlik derecesi 1 iken sabitler
            # Sol Uç (z=0): F1 = c1, M1 = c2
            # Sağ Uç (z=L): F2 = -c1, M2 = c1*L - c2 (Denge denklemlerinden)
            K[:, i] = [c[0], c[1], -c[0], c[0]*L_val - c[1]]
            
        # --- KÜTLE MATRİSİ (M) ---
        # M_ij = int(rho * A * Ni * Nj) dz
        M = np.zeros((4,4))
        
        # Hız için lambda fonksiyonları
        A_f = sp.lambdify(z, sp.nsimplify(self.A_expr), 'numpy')
        
        # Logaritmik terimler için güvenli modül
        mod = [{'log': np.lib.scimath.log}, 'numpy']
        Y1_f = sp.lambdify(z, Y1, mod)
        Y2_f = sp.lambdify(z, Y2, mod)
        
        # i. şekil fonksiyonunun z noktasındaki değerini hesaplayan yardımcı fonksiyon
        def get_Ni(pts, col):
            c = C_inv[:, col]
            # Ni(z) = c1*Y1 + c2*Y2 + c3*z + c4
            val = c[0]*Y1_f(pts) + c[1]*Y2_f(pts) + c[2]*pts + c[3]
            return np.real(val) # Sadece reel kısım
            
        def integrand(pts, i, j):
            return self.rho * A_f(pts) * get_Ni(pts, i) * get_Ni(pts, j)
            
        # Sayısal İntegral (Gaussian Quadrature)
        for i in range(4):
            for j in range(i, 4):
                val, _ = fixed_quad(integrand, 0, L_val, args=(i,j), n=30)
                M[i,j] = M[j,i] = val
                
        return K, M

# ==========================================
# 2. SINIF: SABİT KESİTLİ SİSTEM (STEPWISE)
# ==========================================
class StepwiseSystem:
    def __init__(self, N_elem, L, h_start, h_end, b, E, rho):
        self.nodes = np.linspace(0, L, N_elem+1)
        self.E = E
        self.rho = rho
        self.dof = (N_elem + 1) * 2
        
        # Eleman Özellikleri (Ortalama Yükseklik)
        self.K_global = np.zeros((self.dof, self.dof))
        self.M_global = np.zeros((self.dof, self.dof))
        
        slope = (h_start - h_end) / L
        
        for i in range(N_elem):
            x1, x2 = self.nodes[i], self.nodes[i+1]
            Le = x2 - x1
            x_mid = (x1 + x2) / 2
            h_mid = h_start - slope * x_mid
            
            I_avg = (b * h_mid**3) / 12
            A_avg = b * h_mid
            
            # Lokal Matrisler (Bernoulli-Euler Standard)
            EI = E * I_avg
            k_loc = (EI / Le**3) * np.array([
                [12, 6*Le, -12, 6*Le],
                [6*Le, 4*Le**2, -6*Le, 2*Le**2],
                [-12, -6*Le, 12, -6*Le],
                [6*Le, 2*Le**2, -6*Le, 4*Le**2]
            ])
            
            mu = rho * A_avg * Le / 420
            m_loc = mu * np.array([
                [156, 22*Le, 54, -13*Le],
                [22*Le, 4*Le**2, 13*Le, -3*Le**2],
                [54, 13*Le, 156, -22*Le],
                [-13*Le, -3*Le**2, -22*Le, 4*Le**2]
            ])
            
            # Montaj
            idx = [2*i, 2*i+1, 2*(i+1), 2*(i+1)+1]
            for r in range(4):
                for c in range(4):
                    self.K_global[idx[r], idx[c]] += k_loc[r,c]
                    self.M_global[idx[r], idx[c]] += m_loc[r,c]

    def solve_static(self, F_vector):
        # Ankastre (Node 0 Fixed -> DOF 0,1)
        free = np.arange(2, self.dof)
        K_red = self.K_global[np.ix_(free, free)]
        F_red = F_vector[free]
        
        U_red = np.linalg.solve(K_red, F_red)
        
        U_total = np.zeros(self.dof)
        U_total[free] = U_red
        return U_total

    def solve_dynamic(self, num_modes=2):
        free = np.arange(2, self.dof)
        K_red = self.K_global[np.ix_(free, free)]
        M_red = self.M_global[np.ix_(free, free)]
        
        vals, vecs = eigh(K_red, M_red)
        freqs = np.sqrt(np.abs(vals)) / (2*np.pi)
        return freqs[:num_modes]

# ==========================================
# 3. ANA ÇALIŞTIRMA BLOĞU
# ==========================================
if __name__ == "__main__":
    # PARAMETRELER
    L = 5.0          # m
    b = 0.2          # m
    h_start = 0.4    # m
    h_end = 0.2      # m
    E = 200e9        # Pa
    rho = 7850       # kg/m3
    P_load = -10000  # N (Uçtan Tekil Yük)
    
    # Geometri Fonksiyonları (Sembolik)
    z = sp.symbols('z')
    slope = sp.Rational(4, 100) # (0.4-0.2)/5 = 0.04
    h_sym = sp.nsimplify(h_start) - slope * z
    I_sym = (sp.nsimplify(b) * h_sym**3) / 12
    A_sym = sp.nsimplify(b) * h_sym

    print("\n" + "="*60)
    print("BÖLÜM 1: DEĞİŞKEN KESİTLİ TEK ELEMAN (MATRİSLER)")
    print("="*60)
    
    var_elem = VariableBeamElement(E, I_sym, A_sym, L, rho)
    K_exact, M_exact = var_elem.calculate_matrices()
    
    # Matrisleri Yazdır
    np.set_printoptions(precision=2, linewidth=150, suppress=True)
    print("\n--- EXACT RİJİTLİK MATRİSİ (K) [4x4] ---")
    print(K_exact)
    
    print("\n--- CONSISTENT KÜTLE MATRİSİ (M) [4x4] ---")
    print(M_exact)
    
    print("\n" + "="*60)
    print("BÖLÜM 2 & 3: DEĞİŞKEN KESİT STATİK VE DİNAMİK SONUÇLAR")
    print("="*60)
    
    # Tek elemanlı çözüm için manuel çözüm (Sınıf kullanmadan direkt matrislerle)
    # Sınır Şartları: Sol Ankastre (DOF 0, 1 Tutulu) -> İndirgenmiş 2x2 sistem
    K_red = K_exact[2:, 2:]
    M_red = M_exact[2:, 2:]
    F_red = np.array([P_load, 0]) # [v2, theta2]
    
    # Statik
    U_red = np.linalg.solve(K_red, F_red)
    tip_disp_exact = U_red[0] * 1000 # mm
    tip_rot_exact = U_red[1]         # rad
    
    print(f"Statik Uç Çökmesi (v) : {tip_disp_exact:.4f} mm")
    print(f"Statik Uç Dönmesi (θ) : {tip_rot_exact:.6f} rad")
    
    # Dinamik
    evals, evecs = eigh(K_red, M_red)
    freqs_exact = np.sqrt(np.abs(evals)) / (2*np.pi)
    
    print(f"1. Doğal Frekans      : {freqs_exact[0]:.4f} Hz")
    print(f"2. Doğal Frekans      : {freqs_exact[1]:.4f} Hz")
    
    print("\n" + "="*60)
    print("BÖLÜM 4 & 5: KARŞILAŞTIRMALI ANALİZ (TABLO VE GRAFİK)")
    print("="*60)
    
    # --- REFERANS ÇÖZÜM (N=500 STEPWISE) ---
    print("Referans Çözüm Hesaplanıyor (Stepwise N=500)...")
    ref_sys = StepwiseSystem(500, L, h_start, h_end, b, E, rho)
    
    # Ref Statik
    F_ref = np.zeros(ref_sys.dof)
    F_ref[-2] = P_load
    U_ref = ref_sys.solve_static(F_ref)
    ref_disp = U_ref[-2] * 1000
    
    # Ref Dinamik
    ref_freqs = ref_sys.solve_dynamic(num_modes=2)
    print(f"-> Referans Çökme: {ref_disp:.4f} mm")
    print(f"-> Referans Frekans: {ref_freqs[0]:.4f} Hz")
    
    # --- KARŞILAŞTIRMA DÖNGÜSÜ ---
    N_list = [1, 2, 5, 10, 20, 50, 100]
    data = []
    
    for N in N_list:
        sys = StepwiseSystem(N, L, h_start, h_end, b, E, rho)
        
        # Statik
        F = np.zeros(sys.dof)
        F[-2] = P_load
        u = sys.solve_static(F)
        disp = u[-2] * 1000
        err_stat = abs((disp - ref_disp)/ref_disp)*100
        
        # Dinamik
        fr = sys.solve_dynamic(num_modes=1)
        f1 = fr[0]
        err_dyn = abs((f1 - ref_freqs[0])/ref_freqs[0])*100
        
        data.append({
            "Method": "Stepwise",
            "N": N,
            "Disp (mm)": disp,
            "Disp Error (%)": err_stat,
            "Freq (Hz)": f1,
            "Freq Error (%)": err_dyn
        })
        
    # Sizin Yöntem (N=1 ve N=2 için elle ekleyelim)
    # N=1 zaten hesaplandı (var_elem)
    err_stat_ex1 = abs((tip_disp_exact - ref_disp)/ref_disp)*100
    err_dyn_ex1 = abs((freqs_exact[0] - ref_freqs[0])/ref_freqs[0])*100
    
    data.append({
        "Method": "Variable Exact",
        "N": 1,
        "Disp (mm)": tip_disp_exact,
        "Disp Error (%)": err_stat_ex1, # Rijitlik Exact olduğu için ref_disp ile neredeyse aynı çıkmalı
        "Freq (Hz)": freqs_exact[0],
        "Freq Error (%)": err_dyn_ex1
    })
    
    # Değişken Kesit N=2 (İsteğe bağlı, yöntemin gücünü göstermek için)
    # Burada hızlıca N=2 değişken kesitli model kuralım
    # L/2 uzunluğunda iki eleman
    # Elem 1: 0.4 -> 0.3, Elem 2: 0.3 -> 0.2
    # Bu kısmı basitleştirmek için N=1'i tabloda göstermek yeterli olacaktır.
    
    # Tabloyu Oluştur
    df = pd.DataFrame(data)
    df = df.sort_values(by=["Method", "N"], ascending=[False, True]) # Exact en üste gelsin
    
    print("\nKARŞILAŞTIRMA TABLOSU:")
    print(df.to_string(index=False, float_format="%.4f"))
    
    # # --- GRAFİKLER ---
    # # Stepwise verileri
    # df_step = df[df["Method"] == "Stepwise"]
    
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # # Grafik 1: Statik Çökme Hatası
    # ax1.plot(df_step["N"], df_step["Disp Error (%)"], 'bo-', label='Sabit Kesitli (Stepwise)')
    # ax1.plot(1, err_stat_ex1, 'ro', markersize=10, label=f'Değişken Kesit (Exact) N=1\nHata: %{err_stat_ex1:.4f}')
    # ax1.set_title("Statik Çökme Hata Analizi")
    # ax1.set_xlabel("Eleman Sayısı")
    # ax1.set_ylabel("Hata (%)")
    # ax1.set_xscale('log')
    # ax1.grid(True, which="both", ls="--")
    # ax1.legend()
    
    # # Grafik 2: Dinamik Frekans Hatası
    # ax2.plot(df_step["N"], df_step["Freq Error (%)"], 'go-', label='Sabit Kesitli (Stepwise)')
    # ax2.plot(1, err_dyn_ex1, 'ro', markersize=10, label=f'Değişken Kesit (Exact) N=1\nHata: %{err_dyn_ex1:.4f}')
    # ax2.set_title("1. Doğal Frekans Hata Analizi")
    # ax2.set_xlabel("Eleman Sayısı")
    # ax2.set_ylabel("Hata (%)")
    # ax2.set_xscale('log')
    # ax2.grid(True, which="both", ls="--")
    # ax2.legend()
    
    # plt.tight_layout()
    # plt.savefig('comparison_final_results.png')
    # print("\nGrafik 'comparison_final_results.png' olarak kaydedildi.")

    # --- GRAFİKLER (ENGLISH FOR SAGE JOURNAL) ---
    # Stepwise verileri
    df_step = df[df["Method"] == "Stepwise"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Grafik 1: Static Displacement Error Analysis
    ax1.plot(df_step["N"], df_step["Disp Error (%)"], 'bo-', label='Prismatic (Stepwise)')
    ax1.plot(1, err_stat_ex1, 'ro', markersize=10, label=f'Non-Prismatic (Exact) N=1\nError: {err_stat_ex1:.4f}%')
    ax1.set_title("Static Displacement Error Analysis")
    ax1.set_xlabel("Number of Elements (N)")
    ax1.set_ylabel("Relative Error (%)")
    ax1.set_xscale('log')
    ax1.grid(True, which="both", ls="--")
    ax1.legend()
    
    # Grafik 2: Natural Frequency Error Analysis
    ax2.plot(df_step["N"], df_step["Freq Error (%)"], 'go-', label='Prismatic (Stepwise)')
    ax2.plot(1, err_dyn_ex1, 'ro', markersize=10, label=f'Non-Prismatic (Exact) N=1\nError: {err_dyn_ex1:.4f}%')
    ax2.set_title("1st Natural Frequency Error Analysis")
    ax2.set_xlabel("Number of Elements (N)")
    ax2.set_ylabel("Relative Error (%)")
    ax2.set_xscale('log')
    ax2.grid(True, which="both", ls="--")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('Fig5_Convergence.png', dpi=300) # Kaydetme adını ve kalitesini makale için optimize ettim
    print("\nGrafik 'Fig5_Convergence.png' olarak 300 DPI kalitesinde kaydedildi.")