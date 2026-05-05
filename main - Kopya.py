from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
from datetime import datetime
import uuid, os, re, html
from io import BytesIO
from openai import OpenAI

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

app = FastAPI(title="Akokul Agent", version="10.0")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MEMORY = {}
DB = {"assignments": {}, "reports": {}, "class_reports": {}}


class AssignmentCreate(BaseModel):
    teacher_name: str
    class_name: str
    subject: str
    topic: str
    description: str


class SubmissionCreate(BaseModel):
    assignment_id: str
    student_name: str
    answer: str


class BulkStudent(BaseModel):
    student_name: str
    answer: str


class BulkSubmission(BaseModel):
    assignment_id: str
    students: list[BulkStudent]


def now():
    return datetime.utcnow().isoformat()


def ask_openai(prompt: str, temperature: float = 0.4):
    if not os.getenv("OPENAI_API_KEY"):
        return "AI ERROR: OPENAI_API_KEY bulunamadı."

    try:
        res = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Sen adil, dikkatli ve Türkiye müfredatına uygun bir öğretmen asistanısın."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        return res.choices[0].message.content
    except Exception as e:
        return f"AI ERROR: {str(e)}"


def extract_score(text: str):
    match = re.search(r"TOPLAM PUAN\s*[:\n ]+([0-9]{1,3})", text or "", re.IGNORECASE)
    if match:
        return min(100, max(0, int(match.group(1))))

    nums = re.findall(r"\b([0-9]{1,3})\b", text or "")
    for n in nums:
        v = int(n)
        if 0 <= v <= 100:
            return v
    return None


def risk_from_score(score):
    if score is None:
        return "unknown"
    if score < 60:
        return "high"
    if score < 75:
        return "medium"
    return "low"


def risk_label(risk):
    return {
        "high": "Riskli öğrenci - Ek destek önerilir",
        "medium": "Orta risk - Kısa tekrar ve takip önerilir",
        "low": "İyi durumda - Normal takip yeterli",
    }.get(risk, "Puan okunamadı")


def generate_homework(req):
    return ask_openai(f"""
Ders: {req.subject}
Sınıf: {req.class_name}
Konu: {req.topic}
Öğretmen isteği: {req.description}

ZORUNLU:
- Tam olarak 8 soru üret.
- Her soru 12.5 puan.
- Kolaydan zora ilerlesin.
- Cevap anahtarı 8 madde olsun.
- Türkçe yaz.
- Formatı bozma.

FORMAT:

### ÖDEV BAŞLIĞI
...

### KAZANIMLAR
- ...
- ...
- ...

### SORULAR
1. ...
2. ...
3. ...
4. ...
5. ...
6. ...
7. ...
8. ...

### CEVAP ANAHTARI
1. ...
2. ...
3. ...
4. ...
5. ...
6. ...
7. ...
8. ...

### PUANLAMA
Her soru 12.5 puandır. Toplam 100 puan.

### ÖĞRETMENE NOT
...
""", 0.75)


def analyze_answer(assignment_content, answer, history):
    return ask_openai(f"""
Aşağıdaki 8 soruluk ödev ve cevap anahtarına göre öğrencinin her cevabını ayrı ayrı değerlendir.

ÖDEV VE CEVAP ANAHTARI:
{assignment_content}

ÖĞRENCİ CEVAPLARI:
{answer}

ÖĞRENCİ GEÇMİŞİ:
{history}

PUANLAMA:
- 8 soru var.
- Her soru 12.5 puan.
- Boş cevap 0.
- Yanlış cevap 0.
- Kısmi doğru cevap 2.5 / 5 / 7.5 / 10 olabilir.
- Tam doğru cevap 12.5.
- Yanlış cevaba yüksek puan verme.

FORMATI BOZMA:

### TOPLAM PUAN
85

### SORU BAZLI PUANLAMA
1. Soru: .../12.5 - gerekçe
2. Soru: .../12.5 - gerekçe
3. Soru: .../12.5 - gerekçe
4. Soru: .../12.5 - gerekçe
5. Soru: .../12.5 - gerekçe
6. Soru: .../12.5 - gerekçe
7. Soru: .../12.5 - gerekçe
8. Soru: .../12.5 - gerekçe

### DOĞRULUK ANALİZİ
- ...

### EKSİKLER
- ...

### ÖĞRENCİYE AÇIKLAMA
...

### ÖĞRETMENE ÖNERİ
...

### VELİYE KISA NOT
...
""", 0.2)


def generate_teacher_advice(class_report, assignment):
    compact_results = []
    for r in class_report["results"]:
        compact_results.append({
            "student_name": r["student_name"],
            "score": r["score"],
            "risk": r["risk"],
            "risk_label": r["risk_label"],
        })

    return ask_openai(f"""
Sen deneyimli bir öğretmen koçusun.

Aşağıdaki sınıf analizine göre öğretmene uygulanabilir aksiyon planı çıkar.

DERS: {assignment.get("subject")}
KONU: {assignment.get("topic")}
SINIF: {assignment.get("class_name")}

SINIF ÖZETİ:
Ortalama: {class_report.get("average_score")}
En yüksek: {class_report.get("max_score")}
En düşük: {class_report.get("min_score")}
Riskli öğrenci sayısı: {class_report.get("high_risk_count")}

ÖĞRENCİ SONUÇLARI:
{compact_results}

ZORUNLU FORMAT:

### AI ÖĞRETMEN ÖNERİLERİ
- ...

### RİSKLİ ÖĞRENCİ AKSİYONU
- ...

### SINIF İÇİ 20 DAKİKALIK TEKRAR PLANI
1. ...
2. ...
3. ...

### EK ÖDEV ÖNERİSİ
- ...

### VELİ İLETİŞİM NOTU
...
""", 0.3)


def register_pdf_fonts():
    try:
        pdfmetrics.registerFont(TTFont("TRFont", "C:/Windows/Fonts/arial.ttf"))
        pdfmetrics.registerFont(TTFont("TRFontBold", "C:/Windows/Fonts/arialbd.ttf"))
        return "TRFont", "TRFontBold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def pdf_styles():
    main, bold = register_pdf_fonts()
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TitleTR", parent=styles["Title"], fontName=bold, fontSize=22, leading=26, textColor=colors.HexColor("#1d4ed8"), spaceAfter=14),
        "meta": ParagraphStyle("MetaTR", parent=styles["Normal"], fontName=main, fontSize=10.5, leading=15, textColor=colors.HexColor("#334155")),
        "heading": ParagraphStyle("HeadingTR", parent=styles["Heading2"], fontName=bold, fontSize=14, leading=18, textColor=colors.white, backColor=colors.HexColor("#1d4ed8"), borderPadding=8, spaceBefore=12, spaceAfter=8),
        "body": ParagraphStyle("BodyTR", parent=styles["Normal"], fontName=main, fontSize=11, leading=16, textColor=colors.HexColor("#111827"), spaceAfter=6),
        "footer": ParagraphStyle("FooterTR", parent=styles["Normal"], fontName=main, fontSize=9, leading=12, textColor=colors.HexColor("#64748b"), alignment=1),
    }


def add_text(story, text, heading, body):
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            story.append(Spacer(1, 5))
        elif line.startswith("###"):
            story.append(Paragraph(html.escape(line.replace("###", "").strip()), heading))
        else:
            story.append(Paragraph(html.escape(line), body))


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Akokul Agent v10</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Arial,sans-serif;background:#eef2ff;color:#0f172a}
header{background:linear-gradient(135deg,#020617,#1d4ed8);color:white;padding:34px 42px}
header h1{margin:0;font-size:38px} header p{color:#dbeafe}
main{padding:28px 42px;display:grid;gap:22px}
.stats,.grid,.output{display:grid;gap:18px}.stats{grid-template-columns:repeat(4,1fr)}.grid{grid-template-columns:1fr 1fr}.output{grid-template-columns:1.1fr .9fr}
.stat,.card,.panel{background:white;border-radius:22px;padding:24px;box-shadow:0 14px 35px rgba(15,23,42,.10)}
.stat b{font-size:24px;display:block}.stat span{color:#64748b;font-size:13px}
label{display:block;font-weight:700;font-size:13px;color:#334155;margin-bottom:6px}
input,textarea{width:100%;border:1px solid #cbd5e1;background:#f8fafc;border-radius:12px;padding:12px;margin-bottom:12px;font-size:15px}
textarea{min-height:74px}
button,a.btn{width:100%;display:block;text-align:center;text-decoration:none;background:linear-gradient(135deg,#2563eb,#1e40af);color:white;border:0;border-radius:14px;padding:14px;font-weight:800;cursor:pointer;margin-top:8px}
button.secondary,a.secondary{background:linear-gradient(135deg,#64748b,#334155)}
button.green,a.green{background:linear-gradient(135deg,#16a34a,#166534)}
button.purple,a.purple{background:linear-gradient(135deg,#7c3aed,#4c1d95)}
button.orange,a.orange{background:linear-gradient(135deg,#f97316,#c2410c)}
.result-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:16px;padding:18px;white-space:pre-wrap;line-height:1.55;min-height:300px}
.result-box h3{color:#1d4ed8}
.idbox{background:#eff6ff;border:1px dashed #2563eb;color:#1e3a8a;padding:10px;border-radius:12px;font-size:13px;margin-bottom:14px;word-break:break-all}
.badge{display:inline-block;background:#dbeafe;color:#1e40af;padding:7px 11px;border-radius:999px;font-size:12px;font-weight:800;margin-right:8px}
.loader{display:none;color:#2563eb;font-weight:800;margin-top:12px}
.answer-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.answer-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:14px;padding:12px}.answer-box label{color:#1d4ed8}
.student-card{border:1px solid #e2e8f0;background:#f8fafc;border-radius:16px;padding:14px;margin:12px 0}
.table{width:100%;border-collapse:collapse}.table th,.table td{border-bottom:1px solid #e2e8f0;padding:10px;text-align:left}.table th{color:#1d4ed8}
.advice{background:#fff7ed;border:1px solid #fdba74;border-radius:16px;padding:18px;margin-top:16px;color:#7c2d12}
.advice h3{color:#c2410c}
@media(max-width:1050px){.grid,.output,.stats,.answer-grid{grid-template-columns:1fr}header,main{padding-left:20px;padding-right:20px}}
</style>
</head>
<body>
<header><h1>Akokul Agent Platformu v10</h1><p>Class Intelligence + AI Öğretmen Öneri Motoru</p></header>
<main>
<section class="stats">
<div class="stat"><b>8 Soru</b><span>Dinamik ödev</span></div>
<div class="stat"><b>Sınıf</b><span>Toplu analiz</span></div>
<div class="stat"><b>AI Koç</b><span>Öğretmen önerisi</span></div>
<div class="stat"><b>PDF</b><span>Sınıf raporu</span></div>
</section>

<section class="grid">
<div class="card">
<span class="badge">STEP 1</span><h2>Ödev Oluştur</h2>
<label>Öğretmen</label><input id="teacherName" value="Ayşe Öğretmen">
<label>Sınıf</label><input id="className" value="7-A">
<label>Ders</label><input id="subjectName" value="Matematik">
<label>Konu</label><input id="topicName" value="Oran-Orantı">
<label>İstek</label><textarea id="descriptionText">8 soruluk, kolaydan zora giden, cevap anahtarlı bir ödev hazırla.</textarea>
<button onclick="createAssignment()">Ödevi Oluştur</button>
<div id="createLoader" class="loader">OpenAI ödevi hazırlıyor...</div>
<a id="pdfBtn" class="btn" style="display:none" target="_blank">Ödev PDF İndir</a>
</div>

<div class="card">
<span class="badge">STEP 2</span><h2>Sınıf Listesi</h2>
<label>Öğrenciler</label>
<textarea id="studentList">Ali
Ayşe
Mehmet
Zeynep</textarea>
<button class="purple" onclick="buildClassForms()">Sınıf Cevap Formunu Oluştur</button>
<button class="secondary" onclick="fillClassDemo()">Demo Cevapları Doldur</button>
<button class="green" onclick="submitClass()">Tüm Sınıfı Değerlendir</button>
<div id="bulkLoader" class="loader">OpenAI sınıfı değerlendiriyor ve öğretmen önerisi üretiyor...</div>
<a id="classPdfBtn" class="btn green" style="display:none" target="_blank">Sınıf Raporu PDF İndir</a>
</div>
</section>

<section class="grid">
<div class="card">
<h2>Öğrenci Cevap Formları</h2>
<div id="classForms" class="result-box">Önce sınıf cevap formunu oluştur.</div>
</div>
<div class="card">
<h2>Sınıf Sonuç Özeti</h2>
<div id="classSummary" class="result-box">Henüz toplu analiz yapılmadı.</div>
</div>
</section>

<section class="output">
<div class="panel">
<h2>Üretilen Ödev</h2>
<div id="assignmentMeta" class="idbox">Henüz ödev oluşturulmadı.</div>
<div id="assignmentOutput" class="result-box">Sol taraftan ödev oluştur.</div>
</div>
<div class="panel">
<h2>Detaylı Sonuçlar</h2>
<div id="analysisOutput" class="result-box">Sınıf analizi burada listelenecek.</div>
</div>
</section>
</main>

<script>
function escapeHtml(text){return String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;")}
function formatText(text){let safe=escapeHtml(text);safe=safe.replaceAll("### ","<h3>");safe=safe.replaceAll("\\n","<br>");return safe}
function students(){return studentList.value.split("\\n").map(x=>x.trim()).filter(Boolean)}
function buildClassForms(){
 const names=students(); let html="";
 names.forEach((name,idx)=>{
   html+=`<div class="student-card"><h3>${escapeHtml(name)}</h3><div class="answer-grid">`;
   for(let i=1;i<=8;i++){html+=`<div class="answer-box"><label>${i}. Soru</label><textarea id="s_${idx}_${i}"></textarea></div>`}
   html+=`</div></div>`;
 });
 classForms.innerHTML=html || "Öğrenci yok.";
}
function fillClassDemo(){
 if(classForms.innerText.includes("Önce")) buildClassForms();
 students().forEach((name,idx)=>{
   for(let i=1;i<=8;i++){
     let el=document.getElementById(`s_${idx}_${i}`);
     if(!el) continue;
     const samples=[
       "Oran iki çokluğun karşılaştırılmasıdır.",
       "Orantı iki oranın eşit olmasıdır.",
       "Bilmiyorum.",
       "",
       "12/18 sadeleşirse 2/3 olur.",
       "75 TL.",
       "300 km.",
       "Tariflerde, haritada ve hız hesabında kullanılır."
     ];
     el.value=samples[(i+idx)%8];
   }
 });
}
function buildStudentAnswer(idx){
 let out=[];
 for(let i=1;i<=8;i++){
   let el=document.getElementById(`s_${idx}_${i}`);
   let val=el ? el.value.trim() : "";
   out.push(i + ") " + (val ? val : "[BOŞ CEVAP]"));
 }
 return out.join("\\n");
}
async function createAssignment(){
 createLoader.style.display="block"; assignmentOutput.innerHTML="Hazırlanıyor..."; classPdfBtn.style.display="none";
 const payload={teacher_name:teacherName.value,class_name:className.value,subject:subjectName.value,topic:topicName.value,description:descriptionText.value};
 const res=await fetch("/assignments",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
 const data=await res.json(); createLoader.style.display="none";
 if(data.assignment){
  assignmentMeta.innerText="Assignment ID: "+data.assignment.id;
  assignmentOutput.innerHTML=formatText(data.assignment.content);
  window.currentAssignmentId=data.assignment.id;
  pdfBtn.style.display="block"; pdfBtn.href="/assignments/"+data.assignment.id+"/pdf";
 }else assignmentOutput.innerText=JSON.stringify(data,null,2);
}
async function submitClass(){
 if(!window.currentAssignmentId){alert("Önce ödev oluştur.");return}
 bulkLoader.style.display="block"; analysisOutput.innerHTML="Sınıf analiz ediliyor...";
 const names=students();
 const payload={assignment_id:window.currentAssignmentId,students:names.map((name,idx)=>({student_name:name,answer:buildStudentAnswer(idx)}))};
 const res=await fetch("/bulk_submissions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
 const data=await res.json(); bulkLoader.style.display="none";
 if(data.class_report){
   let cr=data.class_report;
   classPdfBtn.style.display="block"; classPdfBtn.href="/class_reports/"+cr.id+"/pdf";
   classSummary.innerHTML=`<h3>Sınıf Özeti</h3>
   Ortalama: <b>${cr.average_score}</b><br>
   En yüksek: <b>${cr.max_score}</b><br>
   En düşük: <b>${cr.min_score}</b><br>
   Riskli öğrenci sayısı: <b>${cr.high_risk_count}</b><br><br>
   <table class="table"><tr><th>Öğrenci</th><th>Puan</th><th>Risk</th></tr>`+
   cr.results.map(r=>`<tr><td>${escapeHtml(r.student_name)}</td><td>${r.score}</td><td>${escapeHtml(r.risk_label)}</td></tr>`).join("")+
   `</table>
   <div class="advice">${formatText(cr.teacher_advice)}</div>`;
   analysisOutput.innerHTML=cr.results.map(r=>`<h3>${escapeHtml(r.student_name)} - ${r.score}/100</h3>${formatText(r.analysis)}<hr>`).join("");
 }else analysisOutput.innerText=JSON.stringify(data,null,2);
}
</script>
</body></html>
"""


@app.post("/assignments")
def create_assignment(req: AssignmentCreate):
    aid = str(uuid.uuid4())
    content = generate_homework(req)
    DB["assignments"][aid] = {**req.model_dump(), "id": aid, "content": content, "time": now()}
    return {"assignment": DB["assignments"][aid]}


@app.post("/submissions")
def submit(req: SubmissionCreate):
    if req.assignment_id not in DB["assignments"]:
        return {"error": "Assignment ID yok."}

    MEMORY.setdefault(req.student_name, []).append({"time": now(), "answer": req.answer})
    assignment = DB["assignments"][req.assignment_id]
    analysis = analyze_answer(assignment["content"], req.answer, MEMORY[req.student_name])
    score = extract_score(analysis)
    risk = risk_from_score(score)

    report = {
        "id": str(uuid.uuid4()),
        "assignment_id": req.assignment_id,
        "student_name": req.student_name,
        "student_answer": req.answer,
        "analysis": analysis,
        "score": score,
        "risk": risk,
        "risk_label": risk_label(risk),
        "time": now()
    }
    DB["reports"][report["id"]] = report
    return {"report": report}


@app.post("/bulk_submissions")
def bulk_submissions(req: BulkSubmission):
    if req.assignment_id not in DB["assignments"]:
        return {"error": "Assignment ID yok."}

    assignment = DB["assignments"][req.assignment_id]
    results = []

    for st in req.students:
        single = submit(SubmissionCreate(
            assignment_id=req.assignment_id,
            student_name=st.student_name,
            answer=st.answer
        ))["report"]
        results.append(single)

    scores = [r["score"] for r in results if r["score"] is not None]
    avg = round(sum(scores) / len(scores), 2) if scores else None
    max_score = max(scores) if scores else None
    min_score = min(scores) if scores else None
    high_risk = len([r for r in results if r["risk"] == "high"])

    class_report = {
        "id": str(uuid.uuid4()),
        "assignment_id": req.assignment_id,
        "time": now(),
        "average_score": avg,
        "max_score": max_score,
        "min_score": min_score,
        "high_risk_count": high_risk,
        "results": results,
        "teacher_advice": ""
    }

    class_report["teacher_advice"] = generate_teacher_advice(class_report, assignment)

    DB["class_reports"][class_report["id"]] = class_report
    return {"class_report": class_report}


@app.get("/assignments/{assignment_id}/pdf")
def assignment_pdf(assignment_id: str):
    assignment = DB["assignments"].get(assignment_id)
    if not assignment:
        return Response("Assignment bulunamadı", status_code=404)

    buffer = BytesIO()
    s = pdf_styles()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.5*cm, leftMargin=1.5*cm, topMargin=1.4*cm, bottomMargin=1.4*cm)

    story = [Paragraph("Akokul Agent - Ödev Çıktısı", s["title"])]
    story.append(Paragraph(
        f"<b>Ders:</b> {html.escape(assignment['subject'])} &nbsp;&nbsp; "
        f"<b>Konu:</b> {html.escape(assignment['topic'])} &nbsp;&nbsp; "
        f"<b>Sınıf:</b> {html.escape(assignment['class_name'])}",
        s["meta"]
    ))
    story.append(Spacer(1, 12))
    add_text(story, assignment["content"], s["heading"], s["body"])
    story.append(Spacer(1, 18))
    story.append(Paragraph("Akokul Agent Platformu tarafından oluşturulmuştur.", s["footer"]))

    doc.build(story)
    pdf = buffer.getvalue()
    buffer.close()

    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=akokul_odev_{assignment_id}.pdf"})


@app.get("/class_reports/{class_report_id}/pdf")
def class_report_pdf(class_report_id: str):
    cr = DB["class_reports"].get(class_report_id)
    if not cr:
        return Response("Sınıf raporu bulunamadı", status_code=404)

    assignment = DB["assignments"].get(cr["assignment_id"])

    buffer = BytesIO()
    s = pdf_styles()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.5*cm, leftMargin=1.5*cm, topMargin=1.4*cm, bottomMargin=1.4*cm)

    story = [Paragraph("Akokul Agent - Sınıf Analiz Raporu", s["title"])]

    story.append(Paragraph(
        f"<b>Sınıf:</b> {html.escape(assignment.get('class_name',''))} &nbsp;&nbsp; "
        f"<b>Ders:</b> {html.escape(assignment.get('subject',''))} &nbsp;&nbsp; "
        f"<b>Konu:</b> {html.escape(assignment.get('topic',''))}<br/>"
        f"<b>Ortalama:</b> {cr['average_score']} &nbsp;&nbsp; "
        f"<b>En yüksek:</b> {cr['max_score']} &nbsp;&nbsp; "
        f"<b>En düşük:</b> {cr['min_score']} &nbsp;&nbsp; "
        f"<b>Riskli:</b> {cr['high_risk_count']}",
        s["meta"]
    ))
    story.append(Spacer(1, 12))

    table_data = [[Paragraph("<b>Öğrenci</b>", s["meta"]), Paragraph("<b>Puan</b>", s["meta"]), Paragraph("<b>Risk</b>", s["meta"])]]
    for r in cr["results"]:
        table_data.append([
            Paragraph(html.escape(r["student_name"]), s["meta"]),
            Paragraph(str(r["score"]), s["meta"]),
            Paragraph(html.escape(r["risk_label"]), s["meta"]),
        ])

    table = Table(table_data, colWidths=[5*cm, 3*cm, 9*cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#dbeafe")),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#bfdbfe")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING", (0,0), (-1,-1), 7),
    ]))
    story.append(table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("AI Öğretmen Öneri Motoru", s["heading"]))
    add_text(story, cr.get("teacher_advice", ""), s["heading"], s["body"])
    story.append(Spacer(1, 14))

    for r in cr["results"]:
        story.append(Paragraph(f"{html.escape(r['student_name'])} - {r['score']}/100", s["heading"]))
        add_text(story, r["analysis"], s["heading"], s["body"])

    story.append(Paragraph("Akokul Agent Platformu tarafından oluşturulmuştur.", s["footer"]))

    doc.build(story)
    pdf = buffer.getvalue()
    buffer.close()

    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=akokul_sinif_raporu_{class_report_id}.pdf"})


@app.get("/reports")
def reports():
    return list(DB["reports"].values())


@app.get("/class_reports")
def class_reports():
    return list(DB["class_reports"].values())


@app.get("/health")
def health():
    return {"status": "ok", "openai_key_loaded": bool(os.getenv("OPENAI_API_KEY"))}
