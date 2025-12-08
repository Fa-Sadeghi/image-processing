# 🚀 راهنمای آپلود به GitHub

این راهنما به شما کمک می‌کند پروژه را به GitHub آپلود کنید.

---

## 📋 پیش‌نیازها

1. **Git نصب باشد**
   ```bash
   git --version
   ```
   اگر نصب نیست: [دانلود Git](https://git-scm.com/downloads)

2. **حساب GitHub داشته باشید**
   - ثبت‌نام: [GitHub](https://github.com/signup)

---

## 🎯 مراحل آپلود

### مرحله 1: آماده‌سازی

1. **باز کردن Terminal/CMD** در پوشه پروژه:

```bash
cd /مسیر/به/wound-analysis-simple
```

2. **مطمئن شوید مدل‌ها کپی نشدند:**

```bash
# چک کردن .gitignore
cat .gitignore | grep "\.pth\|\.h5\|\.pt"
```

باید خروجی نشان دهد که این فایل‌ها ignore می‌شوند.

---

### مرحله 2: ساخت Repository در GitHub

1. برو به [GitHub](https://github.com)
2. بزن روی **+** (بالا سمت راست) → **New repository**
3. پر کن:
   - **Repository name**: `wound-analysis`
   - **Description**: "سیستم هوش مصنوعی تحلیل زخم"
   - **Public** یا **Private**: انتخاب کن
   - ⚠️ **هیچ‌کدام را تیک نزن** (نه README، نه .gitignore، نه License)
4. بزن روی **Create repository**

---

### مرحله 3: Push کردن کد

```bash
# 1. شروع Git
git init

# 2. تنظیم اطلاعات (اولین بار)
git config --global user.name "نام شما"
git config --global user.email "your.email@example.com"

# 3. اضافه کردن فایل‌ها
git add .

# 4. اولین commit
git commit -m "Initial commit: سیستم تحلیل زخم"

# 5. اضافه کردن GitHub (جایگزین کنید YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/wound-analysis.git

# 6. تغییر به main
git branch -M main

# 7. Push!
git push -u origin main
```

---

### مرحله 4: احراز هویت

اولین بار که push می‌کنید، از شما می‌پرسد:

#### روش 1: Personal Access Token (توصیه می‌شود)

1. برو به: https://github.com/settings/tokens
2. **Generate new token** → **Generate new token (classic)**
3. انتخاب scope: `repo` (همه موارد)
4. **Generate token**
5. **کپی کن** (فقط یک بار نشون می‌ده!)
6. وقتی Git password می‌خواد، این token رو بده

#### روش 2: SSH Key

```bash
# ساختن SSH key
ssh-keygen -t ed25519 -C "your.email@example.com"

# کپی کردن public key
cat ~/.ssh/id_ed25519.pub
```

بعد:
1. برو به: https://github.com/settings/keys
2. **New SSH key**
3. Paste کن public key
4. تغییر URL:
   ```bash
   git remote set-url origin git@github.com:YOUR_USERNAME/wound-analysis.git
   ```

---

## 📤 آپلود مدل‌ها (جدا از Git)

مدل‌ها بزرگ هستن (~500MB)، **نباید توی Git** باشن.

### گزینه 1: Google Drive

1. آپلود پوشه `models` به Google Drive
2. Share کن و لینک بگیر
3. لینک رو در `README.md` قرار بده:

```markdown
**📥 لینک دانلود**: [دانلود مدل‌ها (500MB)](https://drive.google.com/YOUR_LINK)
```

4. Commit و Push:
```bash
git add README.md
git commit -m "اضافه کردن لینک دانلود مدل‌ها"
git push
```

### گزینه 2: Dropbox

همین کار رو با Dropbox انجام بده.

### گزینه 3: Git LFS (برای فایل‌های بزرگ)

```bash
git lfs install
git lfs track "*.pth"
git lfs track "*.h5"
git lfs track "*.pt"
git add .gitattributes
git commit -m "Add LFS tracking"
git push
```

**توجه:** Git LFS رایگان برای 1GB هست.

---

## ✅ چک کردن موفقیت

### 1. وضعیت Git

```bash
git status
```

باید بگه: `working tree clean`

### 2. Remote

```bash
git remote -v
```

باید URL GitHub رو نشون بده.

### 3. بررسی در وبسایت

برو به:
```
https://github.com/YOUR_USERNAME/wound-analysis
```

باید همه فایل‌ها رو ببینی! 🎉

---

## 🔧 رفع مشکلات

### مشکل 1: Git یافت نشد

```
git: command not found
```

**راه‌حل:** نصب Git از [git-scm.com](https://git-scm.com/downloads)

### مشکل 2: Permission denied

```
Permission denied (publickey)
```

**راه‌حل:** استفاده از HTTPS به جای SSH یا اضافه کردن SSH key

### مشکل 3: Remote وجود دارد

```
fatal: remote origin already exists
```

**راه‌حل:**
```bash
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/wound-analysis.git
```

### مشکل 4: فایل‌های بزرگ

```
remote: error: File is too large
```

**راه‌حل:** مطمئن شوید مدل‌ها در `.gitignore` هستند:

```bash
git rm --cached models/*.pth models/*.h5 models/*.pt
git commit -m "حذف فایل‌های بزرگ"
git push
```

---

## 📝 دستورات مفید Git

### به‌روزرسانی کد

```bash
# اضافه کردن تغییرات
git add .

# Commit
git commit -m "توضیح تغییرات"

# Push
git push
```

### دیدن وضعیت

```bash
# فایل‌های تغییر یافته
git status

# تاریخچه
git log --oneline

# تغییرات
git diff
```

---

## 🎉 تمام شد!

اگه همه چیز درست بود، پروژه‌ت الان روی GitHub هست! 🚀

**لینک پروژه:**
```
https://github.com/YOUR_USERNAME/wound-analysis
```

---

## 📞 کمک بیشتر

- مستندات GitHub: https://docs.github.com
- آموزش Git: https://git-scm.com/docs/gittutorial
- StackOverflow: https://stackoverflow.com/questions/tagged/git

---

**موفق باشی! 💪**
