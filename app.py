
import os, joblib, re, pandas as pd
from google.colab import drive, files
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# إذا كان الملف على Google Drive فك التعليق عن السطرين التاليين وضع المسار الصحيح
# drive.mount('/content/drive')
# INPUT_FILE = '/content/drive/MyDrive/kagle.csv'

INPUT_FILE, OUTPUT_FILE = 'kagle.csv', 'DS after preproseccing.1.xlsx'

if not os.path.exists(INPUT_FILE):
  print("الملف غير موجود في المسار الحالي! اختر الملف الآن لرفعه:")
  uploaded = files.upload()
  INPUT_FILE = list(uploaded.keys())[0]

df = pd.read_csv(INPUT_FILE).dropna(subset=['rating']).copy()

# 111111111111111111
APP_REPLACEMENTS = {'توترز': 'طلبات', 'توتيرز': 'كريم', 'مرسول': 'طلبات', 'جاهز': 'كريم'}
def replace_foreign_apps(text):
  t = str(text)
  for old, new in APP_REPLACEMENTS.items(): t = t.replace(old, new)
  return t
df['review_description'] = df['review_description'].apply(replace_foreign_apps)

# 222222222222222222222222222222222
def clean_arabic_text_remove_emojis(text):
  if pd.isna(text): return ''
  t = re.sub(r'[\u064b-\u0652]|http\S+|www\S+', '', str(text))
  return re.sub(r'\s+', ' ', re.sub(r'[^\w\s\u0600-\u06FF.,!?;:()\-"]+', ' ', t)).strip()
df['cleaned_review'] = df['review_description'].apply(clean_arabic_text_remove_emojis)

# 3333333333333333333333333
FOREIGN_PLACES = [
    'بغداد', 'سوريا', 'مصر', 'دبي', 'السعودية', 'تركيا', 'الكويت', 'الإمارات', 'الرياض', 'جدة',
    'القاهرة', 'لبنان', 'بيروت', 'قطر', 'الدوحة', 'فلسطين', 'القدس', 'المغرب', 'تونس', 'الجزائر',
    'لندن', 'امريكا', 'فرنسا', 'العراق', 'البحرين', 'عمان الامارات', 'مسقط', 'المنامة'
]
df = df[~df['cleaned_review'].str.contains('|'.join(FOREIGN_PLACES), na=False)].copy()

# 444444444444444444444444444444444444444444444444
SECTORS = [
    (['نت', 'النت', 'شبكة', 'اتصال', 'رصيد', 'شريحة', 'تغطية', 'سيم', 'خط', 'اورنج', 'زين', 'ومنية'], 'شركة اتصالات أردنية'),
    (['جهاز', 'تلفزيون', 'شاشة', 'موبايل', 'هاتف', 'كفالة', 'تصليح', 'سماعة', 'لابتوب'], 'متجر أجهزة إلكترونية - إربد'),
    (['فندق', 'غرفة', 'غرف', 'جناح', 'إقامة', 'مسبح', 'بحر', 'حجز', 'افطار', 'خدمة الغرف', 'شاليه'], 'فندق 5 نجوم - عمان'),
    (['سوبرماركت', 'مول', 'بقالة', 'جمعية', 'سعر', 'غالي', 'خصم', 'اسعار', 'سلعة'], 'مول وسوبرماركت تجاري - عمان'),
    (['مطعم', 'مطاعم', 'ماكدونالدز', 'أكل', 'طعام', 'وجبة', 'شعبية', 'فلافل', 'شاورما'], 'مطعم مأكولات شعبية - وسط البلد')
]
def assign_precise_sector(text):
  t = str(text).lower()
  return next((label for keys, label in SECTORS if any(k in t for k in keys)), 'تطبيق توصيل طلبات أردني')
df['company'] = df['cleaned_review'].apply(assign_precise_sector)

# 55555555555555555555555555555555555555555555555555555555555
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['cleaned_review'])
X_train, X_test, y_train, y_test = train_test_split(
    X, df['rating'], test_size=0.2, random_state=42, stratify=df['rating']
)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')

joblib.dump(model, 'munjid_model.pkl')
joblib.dump(vectorizer, 'munjid_vectorizer.pkl')
# 666666666666666666666666666666666666666666666666666666666666666
URGENT_KEYWORDS = [
    'خصم', 'سرقة', 'سيء جدا', 'فاشل', 'تأخير', 'بارد', 'لم يصل',
    'تسمم', 'نصب', 'خدمة سيئة', 'رديئة', 'مش شغال', 'لا يعمل'
]
def assign_priority(row):
  if row['rating'] == 'positive': return 'لا تحتاج للمراجعة (No Action Needed)'
  if row['rating'] == 'negative' and any(w in str(row['cleaned_review']) for w in URGENT_KEYWORDS):
    return 'عاجل (High Action Required)'
  return 'منخفض (Low)'
df['priority'] = df.apply(assign_priority, axis=1)

# 77777777777777777777777777777777777777777777777777777777777777777777
df.to_excel(OUTPUT_FILE, index=False)
files.download(OUTPUT_FILE)
pd.set_option('display.max_columns', None)
df[['review_description', 'cleaned_review', 'company', 'rating', 'priority']].head(50)
