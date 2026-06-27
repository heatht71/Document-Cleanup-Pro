from flask import (
    Flask, render_template, request, redirect,
    url_for, session, send_from_directory, flash
)
import os
import mysql.connector
import torch
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from model_engine import DocumentCleanupPro

# ===============================
# APP CONFIG
# ===============================
app = Flask(__name__)
app.secret_key = "ultimate_ai_key"

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ===============================
# MODEL LOAD
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DocumentCleanupPro().to(device)

if os.path.exists("weights.pth"):
    model.load_state_dict(torch.load("weights.pth", map_location=device))
    model.eval()

# ===============================
# DATABASE
# ===============================
def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="root123",
        database="document_denoising"
    )

# ===============================
# AI INFERENCE
# ===============================
def run_ai_denoise(input_path, output_path):
    """
    Runs model inference and saves cleaned image
    """
    orig_tensor, clean_tensor = model.denoise_image(
        input_path=input_path,
        output_path=output_path,
        device=device
    )
    return orig_tensor, clean_tensor

# ===============================
# HOME
# ===============================
@app.route("/")
def index():
    return render_home()

def render_home(cleaned_img=None, original_img=None, psnr=None, ssim=None):
    labels, psnr_vals, ssim_vals = [], [], []

    if "user_id" in session:
        db = get_db()
        cursor = db.cursor(dictionary=True)
        cursor.execute("""
            SELECT id, psnr_score, ssim_score
            FROM scan_history
            WHERE user_id=%s
            ORDER BY id DESC
            LIMIT 10
        """, (session["user_id"],))
        rows = cursor.fetchall()[::-1]
        cursor.close()
        db.close()

        labels = [f"Scan {r['id']}" for r in rows]
        psnr_vals = [r["psnr_score"] or 0 for r in rows]
        ssim_vals = [r["ssim_score"] or 0 for r in rows]

    return render_template(
        "home.html",
        cleaned_img=cleaned_img,
        original_img=original_img,
        psnr=psnr,
        ssim=ssim,
        labels=labels,
        psnr_vals=psnr_vals,
        ssim_vals=ssim_vals
    )

# ===============================
# SIGNUP
# ===============================
@app.route("/signup", methods=["POST"])
def signup():
    username = request.form["username"]
    email = request.form["email"]
    password = request.form["password"]
    confirm = request.form["confirm_password"]

    if password != confirm:
        flash("Passwords do not match!", "danger")
        return redirect(url_for("index"))

    hashed = generate_password_hash(password)

    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT id FROM users WHERE email=%s", (email,))
    exists = cursor.fetchone()

    if exists:
        flash("Email already registered!", "warning")
    else:
        cursor.execute(
            "INSERT INTO users (username, email, password) VALUES (%s,%s,%s)",
            (username, email, hashed)
        )
        db.commit()
        flash("Account created successfully!", "success")

    cursor.close()
    db.close()
    return redirect(url_for("index"))

# ===============================
# LOGIN
# ===============================
@app.route("/login", methods=["POST"])
def login():
    email = request.form["email"]
    password = request.form["password"]

    db = get_db()
    cursor = db.cursor(dictionary=True)
    cursor.execute("SELECT * FROM users WHERE email=%s", (email,))
    user = cursor.fetchone()
    cursor.close()
    db.close()

    if user and check_password_hash(user["password"], password):
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash("Login successful!", "success")
    else:
        flash("Invalid credentials!", "danger")

    return redirect(url_for("index"))

# ===============================
# LOGOUT
# ===============================
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("index"))

# =============================== 
# IMAGE DENOISING
# ===============================
@app.route("/run_denoising", methods=["POST"])
def run_denoising():
    if "file" not in request.files:
        flash("Please upload an image first.", "warning")
        return redirect(url_for("index"))

    file = request.files["file"]
    filename = secure_filename(file.filename)

    if filename == "":
        flash("Invalid file selected.", "warning")
        return redirect(url_for("index"))

    orig_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(orig_path)

    clean_name = f"cleaned_{filename}"
    clean_path = os.path.join(RESULT_FOLDER, clean_name)

    # AI INFERENCE
    orig_t, clean_t = run_ai_denoise(orig_path, clean_path)

    orig_np = orig_t.squeeze().cpu().numpy()
    clean_np = clean_t.squeeze().cpu().numpy()

    psnr_val = round(psnr_metric(orig_np, clean_np), 2)
    ssim_val = round(ssim_metric(orig_np, clean_np, data_range=1.0), 4)

    # Save history
    if "user_id" in session:
        db = get_db()
        cursor = db.cursor()
        cursor.execute("""
            INSERT INTO scan_history
            (user_id, orig_img, clean_img, psnr_score, ssim_score)
            VALUES (%s,%s,%s,%s,%s)
        """, (
            session["user_id"],
            filename,
            clean_name,
            psnr_val,
            ssim_val
        ))
        db.commit()
        cursor.close()
        db.close()

    # REDIRECT TO RESULT PAGE
    return redirect(url_for(
        'result',
        cleaned_img=clean_name,
        original_img=filename,
        psnr=psnr_val,
        ssim=ssim_val
    ))


# ===============================
# RESULT PAGE
# ===============================
@app.route("/result/<cleaned_img>/<original_img>/<psnr>/<ssim>")
def result(cleaned_img, original_img, psnr, ssim):
    return render_template(
        "home.html",  # or create a separate result.html if you prefer
        cleaned_img=cleaned_img,
        original_img=original_img,
        psnr=psnr,
        ssim=ssim
    )

# ===============================
# DOWNLOAD
# ===============================
@app.route("/download/<filename>")
def download(filename):
    if "user_id" not in session:
        flash("Login required to download.", "danger")
        return redirect(url_for("index"))

    return send_from_directory(RESULT_FOLDER, filename, as_attachment=True)

# ===============================
# PROFILE
# ===============================
@app.route("/profile")
def profile():
    if "user_id" not in session:
        flash("Please login first.", "warning")
        return redirect(url_for("index"))

    db = get_db()
    cursor = db.cursor(dictionary=True)
    cursor.execute("""
        SELECT id, psnr_score, ssim_score, orig_img, clean_img
        FROM scan_history
        WHERE user_id=%s
        ORDER BY id ASC
    """, (session["user_id"],))
    history = cursor.fetchall()
    cursor.close()
    db.close()

    labels = [f"Scan {row['id']}" for row in history]
    psnr_vals = [row["psnr_score"] for row in history]
    ssim_vals = [row["ssim_score"] for row in history]

    return render_template(
        "profile.html",
        history=history,
        labels=labels,
        psnr_vals=psnr_vals,
        ssim_vals=ssim_vals
    )
# ===============================
# DELETE RECORD
# ===============================
@app.route('/delete/<int:id>', methods=["POST"])  # <--- MUST HAVE methods=["POST"]
def delete_record(id):
    if 'user_id' not in session:
        return redirect(url_for('login'))

    db = get_db()
    cursor = db.cursor(dictionary=True)
    
    # Fetch filenames to delete files from folder
    cursor.execute("SELECT orig_img, clean_img FROM scan_history WHERE id = %s", (id,))
    record = cursor.fetchone()

    if record:
        # Delete physical files
        orig_p = os.path.join(app.config["UPLOAD_FOLDER"], record['orig_img'])
        clean_p = os.path.join(app.config["RESULT_FOLDER"], record['clean_img'])
        
        if os.path.exists(orig_p): os.remove(orig_p)
        if os.path.exists(clean_p): os.remove(clean_p)

        # Delete from DB
        cursor.execute("DELETE FROM scan_history WHERE id = %s", (id,))
        db.commit()
        flash(f"Record #{id} has been deleted.", "danger")

    # Check if the table is now empty
    cursor.execute("SELECT COUNT(*) as total FROM scan_history")
    result = cursor.fetchone()
    
    if result['total'] == 0:
        # If no records left, reset the ID counter to 1
        cursor.execute("ALTER TABLE scan_history AUTO_INCREMENT = 1")
        db.commit()
# Check if table is now empty
    cursor.execute("SELECT COUNT(*) as total FROM scan_history")
    if cursor.fetchone()['total'] == 0:
        # Reset the ID back to 1 if no history remains
        cursor.execute("ALTER TABLE scan_history AUTO_INCREMENT = 1")
        db.commit()
    cursor.close()
    db.close()
    return redirect(url_for('profile'))
# ===============================
#CLEAR ALL
# ===============================
@app.route('/clear_all', methods=["POST"])
def clear_all_history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    db = get_db()
    cursor = db.cursor()

    # 1. Fetch all filenames to delete physical files first
    cursor.execute("SELECT orig_img, clean_img FROM scan_history WHERE user_id = %s", (session['user_id'],))
    records = cursor.fetchall()

    for record in records:
        orig_p = os.path.join(app.config["UPLOAD_FOLDER"], record[0])
        clean_p = os.path.join(app.config["RESULT_FOLDER"], record[1])
        if os.path.exists(orig_p): os.remove(orig_p)
        if os.path.exists(clean_p): os.remove(clean_p)

    # 2. Completely empty the table and RESET the ID counter to 1
    # Note: If you want to only clear for ONE user, use DELETE + ALTER.
    # TRUNCATE resets the whole table for everyone.
    cursor.execute("TRUNCATE TABLE scan_history")
    
    db.commit()
    cursor.close()
    db.close()

    flash("All history cleared. ID counter reset to 1.", "success")
    return redirect(url_for('profile'))
# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
