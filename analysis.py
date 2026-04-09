import pandas as pd
from sklearn.cluster import KMeans


import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.cluster import KMeans

# -----------------------------
# المرحلة 1: إنشاء بيانات تجريبية
# -----------------------------
data = pd.DataFrame({
    "date": pd.date_range(start="2026-01-01", periods=20, freq="D"),
    "product": ["Product A","Product B","Product C","Product D"] * 5,
    "sales": [120,200,150,180,220,170,130,210,160,190,
              140,230,175,185,225,165,135,205,155,195],
    "quantity": [10,15,12,14,16,13,11,15,12,14,
                 13,17,12,15,18,14,12,16,13,15],
    "price": [12,13,12.5,12.8,13.2,12.7,11.9,13.1,12.4,12.9,
              12.3,13.4,12.6,12.7,13.5,12.8,12.0,13.2,12.5,13.0],
    "region": ["East","West","North","South"] * 5
})

print("✅ تم إنشاء بيانات تجريبية")
print(data.head())

# -----------------------------
# المرحلة 2: تنظيف البيانات
# -----------------------------
data.dropna(inplace=True)
data.drop_duplicates(inplace=True)
data['date'] = pd.to_datetime(data['date'])
print("✅ تم تنظيف البيانات")

# -----------------------------
# المرحلة 3: التحليل الاستكشافي (EDA)
# -----------------------------
print("📊 إحصائيات وصفية:")
print(data.describe())

# مصفوفة الارتباط للأعمدة الرقمية فقط
numeric_cols = ['sales','quantity','price']
sns.heatmap(data[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# اتجاهات المبيعات عبر الزمن
data.groupby('date')['sales'].sum().plot(kind='line')
plt.title('Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.show()

# أفضل المنتجات
top_products = data.groupby('product')['sales'].sum().nlargest(10)
top_products.plot(kind='bar')
plt.title('Top Products by Sales')
plt.xlabel('Product')
plt.ylabel('Sales')
plt.show()

# -----------------------------
# المرحلة 4: التحليل المتقدم (Clustering)
# -----------------------------
X = data[['sales','quantity','price']]
kmeans = KMeans(n_clusters=3)
data['cluster'] = kmeans.fit_predict(X)
print("📌 أول 5 صفوف بعد التجزئة:")
print(data[['sales','quantity','price','cluster']].head())

# -----------------------------
# المرحلة 5: حفظ البيانات النظيفة
# -----------------------------
data.to_csv("cleaned_sales_data.csv", index=False)
print("✅ تم حفظ البيانات النظيفة في cleaned_sales_data.csv")

# -----------------------------
# المرحلة 6: التصدير إلى Power BI
# -----------------------------
print("📤 الآن يمكنك استيراد ملف cleaned_sales_data.csv في Power BI لبناء لوحة التحكم.")
