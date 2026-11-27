# Features الموديل (8 features)

المرجع: القسم 2 و3 في ملف الخطة وshared/rules.py. الـ target هو `Churn` (Yes = 1، No = 0).

| Feature | النوع | القيم المسموحة | إجباري؟ | لو مش موجود |
| --- | --- | --- | --- | --- |
| tenure | رقم صحيح | 0 إلى 72 (شهور) | إجباري | error: MISSING_FIELDS |
| Contract | نص | Month-to-month / One year / Two year | إجباري | error: MISSING_FIELDS |
| MonthlyCharges | رقم | أكبر من 0 | إجباري | error: MISSING_FIELDS |
| InternetService | نص | DSL / Fiber optic / No | إجباري | error: MISSING_FIELDS |
| PaymentMethod | نص | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) | إجباري | error: MISSING_FIELDS |
| TotalCharges | رقم | أي رقم | اختياري | يتحسب tenure × MonthlyCharges |
| TechSupport | نص | Yes / No / No internet service | اختياري | No لو فيه إنترنت، No internet service لو مفيش |
| OnlineSecurity | نص | Yes / No / No internet service | اختياري | نفس TechSupport |

## قواعد التناسق (قرار 6)

- `InternetService = No` و`TechSupport` أو `OnlineSecurity` = `No` يتحولوا تلقائياً لـ `No internet service` ويتسجلوا في `assumed_defaults`.
- `InternetService = No` مع `Yes`: `INVALID_INPUT`.
- فيه إنترنت (DSL / Fiber optic) مع `No internet service`: `INVALID_INPUT`.

## تحويلات الموديل

- **أرقام** (tenure, MonthlyCharges, TotalCharges): `StandardScaler`.
- **نصوص** (Contract, InternetService, PaymentMethod, TechSupport, OnlineSecurity): `OneHotEncoder(handle_unknown='ignore')` من غير `drop`.
- أسماء العوامل في `top_factors` من غير بادئة: `tenure` و`Contract_Month-to-month`.

## مخرجات predict_churn

| الحقل | الوصف |
| --- | --- |
| prediction | `Churn` لو الاحتمال 0.5 أو أكتر، وإلا `No Churn` |
| churn_probability | الاحتمال مقرّب لرقمين |
| risk_level | Low (أقل من 0.35) / Medium (0.35 إلى 0.65) / High (أعلى من 0.65)، من الاحتمال قبل التقريب |
| top_factors | أعلى 3 عوامل، و`impact` إما `increases` أو `decreases` (تأثيرها على احتمال الـ churn) |
| segments, plan, eligible_offers | من shared/rules.py وليس من الموديل |
| assumed_defaults | القيم اللي الأداة افترضتها والـ Agent لازم يقولها للمستخدم |

## أكواد الأخطاء

`INVALID_INPUT` / `MISSING_FIELDS` / `TOOL_ERROR` (ومعاها `missing_fields` لو ناقص حاجة).
