import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Regressiya modellari va baholash metrikalarini yuklab olamiz
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Konsolda har bir bo'limni chiroyli ajratib ko'rsatish uchun yordamchi funksiya
def konsol_sarlavhasi(matn):
    print("\n" + "=" * 85)
    print(matn.upper())
    print("=" * 85)

# -----------------------------------------------------------------------------------------
# ASOSIY FUNKSIYA: SOF REGRESSIYA PIPELINE (KONVEYER)
# -----------------------------------------------------------------------------------------
def mukammal_regressiya_tahlili(fayl_nomi, target_ustun, drop_ustunlar=None, loyiha_nomi="Loyiha"):
    konsol_sarlavhasi(fayl_nomi + " - Ma'lumotlarni Yuklash va Dastlabki Tahlil")
    
    # 1. Datasetni o'qib olamiz
    df = pd.read_csv(fayl_nomi)
    print(f"Datasetning dastlabki o'lchami (qator, ustun): {df.shape}")
    print("\nLoyiha boshidagi dastlabki 5 ta qator:")
    print(df.head())
    
    # Takrorlangan (dublikat) qatorlar modelga salbiy ta'sir qilmasligi uchun o'chiramiz
    df = df.drop_duplicates()
    
    # Bizga bashorat uchun umuman kerak bo'lmagan ID yoki uzun matnli unikal ustunlarni o'chiramiz
    if drop_ustunlar is not None:
        df = df.drop(columns=drop_ustunlar, errors="ignore")
        
    # 2. Bo'sh qolgan (Null / NaN) qiymatlarni to'ldirish
    sonli_ustunlar = df.select_dtypes(include=["int64", "float64"]).columns
    matnli_ustunlar = df.select_dtypes(include=["object"]).columns
    
    # Sonli ustunlardagi bo'shliqlarni o'rtacha qiymat (mediana) bilan to'ldiramiz
    for col in sonli_ustunlar:
        df[col] = df[col].fillna(df[col].median())
        
    # Matnli (kategorik) ustunlardagi bo'shliqlarni eng ko'p takrorlangan qiymat (moda) bilan to'ldiramiz
    for col in matnli_ustunlar:
        df[col] = df[col].fillna(df[col].mode()[0])
        
    # 3. Outlier (g'ayritabiiy katta yoki juda kichik xato) qiymatlarni IQR metodi bilan tozalash
    # Bu qadam chiziqli regressiya modellarining aniqligini (R2 score) juda kuchaytiradi
    for col in sonli_ustunlar:
        if col != target_ustun:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            quyi_chegara = Q1 - 1.5 * IQR
            yuqori_chegara = Q3 + 1.5 * IQR
            df = df[(df[col] >= quyi_chegara) & (df[col] <= yuqori_chegara)]
            
    print(f"Dublikat va outlierlar tozalangandan keyingi yangi o'lcham: {df.shape}")
        
    # 4. Korrelyatsiya xaritasi (Heatmap grafik)
    # Qaysi xususiyat target ustunimiz bilan kuchli bog'langanini vizual ko'ramiz
    plt.figure(figsize=(9, 5))
    sns.heatmap(df.select_dtypes(include=["int64", "float64"]).corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title(f"{loyiha_nomi} - Korrelyatsiya Heatmap xaritasi", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.show()
    
    # 5. X (Xususiyatlar) va Y (Target) ga ajratish hamda Matnli ustunlarni One-Hot Encoding qilish
    X = df.drop(columns=[target_ustun])
    y = df[target_ustun]
    
    # Dataset ichidagi matnli ustunlarni (masalan: Davlatlar, tumanlar) avtomat ravishda 0 va 1 sonlariga o'tkazamiz
    X = pd.get_dummies(X, drop_first=True)
    
    # 6. Ma'lumotni 80% o'qitish (Train) va 20% sinov (Test) qismlariga bo'lamiz
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 7. Feature Scaling (Masshtablash)
    # Ustunlardagi sonlar o'lchami har xil bo'lsa (yosh 5, narx 100 000), model adashib qolmasligi uchun standartlashtiramiz
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Natijalarni jadval ko'rinishida yig'ish uchun bo'sh ro'yxat
    loyhadagi_natijalar = []
    
    # 8. To'rtta har xil kuchli Regressiya algoritmlarini o'qitish va solishtirish
    regressiya_modellari = {
        "Linear Regression (Oddiy)": LinearRegression(),
        "Ridge Regression (L2)": Ridge(alpha=1.0),
        "Lasso Regression (L1)": Lasso(alpha=0.1),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    print("\n--> Modellarning sinov ma'lumotlaridagi ko'rsatkichlari:")
    for nom, model in regressiya_modellari.items():
        # Modelni o'qitamiz
        model.fit(X_train_scaled, y_train)
        # Bashorat qilamiz
        y_pred = model.predict(X_test_scaled)
        
        # Metrikalarni hisoblaymiz
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"   * {nom:27} -> R2 Score: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
        loyhadagi_natijalar.append({"Model": nom, "R2_Score": r2, "MAE": mae, "RMSE": rmse})
        
    # 9. Xatoliklar diagnostikasi grafiklari (Linear Regression misolida)
    chiziqli_pred = regressiya_modellari["Linear Regression (Oddiy)"].predict(X_test_scaled)
    xatolik_qiymatlari = y_test.values - chiziqli_pred
    
    plt.figure(figsize=(11, 4))
    # Haqiqiy vs Bashorat grafigi
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, chiziqli_pred, alpha=0.6, color="royalblue", edgecolors="black")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    plt.xlabel("Haqiqiy qiymatlar (Actual)")
    plt.ylabel("Bashoratlar (Predicted)")
    plt.title("Haqiqiy va Bashorat qilingan qiymatlar")
    
    # Residual plot (Xatoliklar tarqalishi)
    plt.subplot(1, 2, 2)
    plt.scatter(chiziqli_pred, xatolik_qiymatlari, alpha=0.6, color="darkorange", edgecolors="black")
    plt.axhline(y=0, color="black", linestyle="--", lw=2)
    plt.xlabel("Bashoratlar (Predicted)")
    plt.ylabel("Xatoliklar (Residuals)")
    plt.title("Xatoliklar (Residual) Tahlili")
    plt.tight_layout()
    plt.show()

    return pd.DataFrame(loyhadagi_natijalar)

# =========================================================================================
# LOYIHALARNI KETMA-KET ISHGA TUSHIRISH (FAQAT REGRESSIYA)
# =========================================================================================

# 1-Loyiha: USA Housing (Amerikadagi uylar narxi regressiyasi)
# Address ustunini olib tashlaymiz, chunki u har bir qatorda takrorlanmas matnli manzil.
usa_summary = mukammal_regressiya_tahlili(
    fayl_nomi="USA_Housing.csv", 
    target_ustun="Price", 
    drop_ustunlar=["Address"], 
    loyiha_nomi="USA Housing Narxlari"
)

# 2-Loyiha: Toshkent uylari narxi regressiyasi (housing_LR)
# 'Unnamed: 0' bu shunchaki qator indeksi, uni model chalkashmasligi uchun o'chiramiz.
toshkent_summary = mukammal_regressiya_tahlili(
    fayl_nomi="housing_LR.csv", 
    target_ustun="price", 
    drop_ustunlar=["Unnamed: 0"], 
    loyiha_nomi="Toshkent Uylari"
)

# 3-Loyiha: 50 Startups (Startaplarning sof foydasi regressiyasi)
# Bu yerda keraksiz ID ustunlar yo'q, hamma ustun foydali.
startap_summary = mukammal_regressiya_tahlili(
    fayl_nomi="50_Startups.csv", 
    target_ustun="Profit", 
    drop_ustunlar=None, 
    loyiha_nomi="50 Startups Foydasi"
)

# =========================================================================================
# YAKUNIY NATIJALAR JAMLANMASI (USTOZGA KO'RSATISH UCHUN TAYYOR JADVALLAR)
# =========================================================================================
konsol_sarlavhasi("Regressiya Topshiriqlari Yakuniy Jamlanma Jadvallari")

print("\n[1] USA HOUSING REGRESSIYA NATIJALARI:")
print(usa_summary.to_string(index=False))

print("\n[2] TOSHKENT HOUSING REGRESSIYA NATIJALARI:")
print(toshkent_summary.to_string(index=False))

print("\n[3] 50 STARTUPS REGRESSIYA NATIJALARI:")
print(startap_summary.to_string(index=False))