# Replace the whole  CSS = """..."""  block in dashboard.py with this.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--r:16px;--sh:0 1px 2px rgba(16,38,30,.05),0 6px 20px -8px rgba(16,38,30,.12);
  --acc2:color-mix(in srgb,__ACCENT__ 65%,#ffffff);}
.stApp{background:radial-gradient(1200px 500px at 85% -10%,__SOFT__ 0%,transparent 60%),__MAIN__;font-size:15px;}
.stApp,.stApp p,.stApp label,.stApp li,.stApp h1,.stApp h2,.stApp h3,.stApp h4,
.stApp input,.stApp textarea,.stApp button p,.stApp td,.stApp th{
  font-family:'Inter',-apple-system,'Segoe UI',Roboto,Arial,sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stStatusWidget"],[data-testid="stAppDeployButton"],.stDeployButton{display:none !important;}
.block-container{padding:1.4rem clamp(.9rem,3vw,2rem) 3rem;max-width:1600px;}
html{-webkit-text-size-adjust:100%;}
[data-testid="stMain"] img,[data-testid="stMain"] video,[data-testid="stMain"] canvas{max-width:100%;height:auto;}
[data-testid="stDataFrame"],[data-testid="stVegaLiteChart"]{max-width:100%;overflow-x:auto;}
[data-testid="stProgress"] > div > div > div{background:linear-gradient(90deg,__ACCENT__,var(--acc2));border-radius:99px;}
[data-testid="stProgress"] > div > div{border-radius:99px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"],section[data-testid="stSidebar"] > div{
  background:linear-gradient(180deg,__SIDE__ 0%,color-mix(in srgb,__SIDE__ 82%,#000) 100%);}
section[data-testid="stSidebar"]{border-right:1px solid rgba(255,255,255,.06);}
section[data-testid="stSidebar"] p,section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,section[data-testid="stSidebar"] small{color:__SIDE_TEXT__;}
section[data-testid="stSidebar"] .block-container{padding-top:1.2rem;}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{background:transparent;}
section[data-testid="stSidebar"] [data-baseweb="select"] > div{
  background:rgba(255,255,255,.95);border-radius:12px;border:1px solid transparent;}
section[data-testid="stSidebar"] [data-baseweb="select"] *{color:#14212b !important;}
ul[role="listbox"] li[aria-selected="true"]{background:__SOFT__ !important;}
section[data-testid="stSidebar"] .sec{font-size:.66rem;letter-spacing:.14em;text-transform:uppercase;
  color:__SIDE_MUTED__;margin:1.4rem 0 .45rem;font-weight:600;display:flex;align-items:center;gap:8px;}
section[data-testid="stSidebar"] .sec::after{content:"";flex:1;height:1px;background:rgba(255,255,255,.08);}
section[data-testid="stSidebar"] .brand{display:flex;align-items:flex-start;gap:11px;padding:12px;
  margin:.2rem 0 1rem;border-radius:14px;background:rgba(255,255,255,.05);
  border:1px solid rgba(255,255,255,.07);font-weight:600;font-size:.8rem;line-height:1.3;color:__SIDE_TEXT__;}
section[data-testid="stSidebar"] .brand img{width:40px;height:40px;border-radius:11px;flex:none;object-fit:cover;
  box-shadow:0 0 0 2px rgba(255,255,255,.12);}
section[data-testid="stSidebar"] .brand small{display:block;font-weight:400;font-size:.72rem;font-style:italic;
  color:__SIDE_MUTED__;margin-top:3px;}
section[data-testid="stSidebar"] button{border:none;background:transparent;border-radius:11px;min-height:2.3rem;
  box-shadow:none;transition:background .15s ease,transform .15s ease;}
section[data-testid="stSidebar"] button:hover{background:rgba(255,255,255,.08);}
section[data-testid="stSidebar"] button:active{transform:scale(.98);}
section[data-testid="stSidebar"] button p{font-size:.86rem;font-weight:500;}
section[data-testid="stSidebar"] button:disabled{opacity:.35;}
.st-key-nav button{justify-content:flex-start;}
.st-key-nav button[kind="primary"],.st-key-nav button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(90deg,rgba(255,255,255,.14),rgba(255,255,255,.04));
  box-shadow:inset 3px 0 0 __ACCENT__;}
.st-key-nav button[kind="primary"] p,.st-key-nav button[data-testid="stBaseButton-primary"] p{color:#fff;font-weight:600;}
.st-key-btn_start button{background:linear-gradient(135deg,__ACCENT__,var(--acc2)) !important;
  box-shadow:0 6px 16px -6px __ACCENT__;}
.st-key-btn_start button p{color:#fff;font-weight:600;}
.st-key-btn_start button:hover{filter:brightness(1.08);}
.st-key-btn_stop button{border:1px solid rgba(255,255,255,.18);}
.st-key-btn_stop button:not(:disabled) p{color:#ffb4b4;}
.st-key-btn_reset button p{color:__SIDE_MUTED__;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
  background:rgba(255,255,255,.06);border:1.5px dashed color-mix(in srgb,__ACCENT__ 70%,transparent);border-radius:14px;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{color:__SIDE_TEXT__ !important;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{
  background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.15);}

/* ---------- header ---------- */
.topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:1.1rem;
  flex-wrap:wrap;padding:14px 18px;background:__CARD__;border:1px solid __BORDER__;border-radius:var(--r);box-shadow:var(--sh);}
.topbar .ttl{display:flex;align-items:center;gap:14px;min-width:0;}
.topbar .logo{width:50px;height:50px;border-radius:14px;flex:none;object-fit:cover;
  box-shadow:0 0 0 3px __SOFT__;}
.topbar h1{font-size:1.02rem;margin:0;padding:0;color:__TEXT__;font-weight:650;letter-spacing:-.012em;line-height:1.25;}
.topbar .sub{color:__MUTED__;font-size:.8rem;margin-top:3px;}
.topbar .sub i{font-style:italic;}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;
  background:__SOFT__;border:1px solid __BORDER__;font-size:.76rem;color:__TEXT__;font-weight:600;white-space:nowrap;flex:none;}
.pill i{width:8px;height:8px;border-radius:50%;display:inline-block;background:#9aa7b0;}
.pill.running i{background:#10b981;animation:pulse 1.6s infinite;}
.pill.paused i{background:#f59e0b;}
.pill.completed i{background:__ACCENT__;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(16,185,129,.55)}100%{box-shadow:0 0 0 9px rgba(16,185,129,0)}}

/* ---------- cards ---------- */
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr));gap:12px;margin-top:14px;}
.grid5{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,140px),1fr));gap:12px;margin:6px 0 16px;}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:12px;margin-top:12px;}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:12px;margin-top:12px;align-items:start;}
.grid1{display:grid;grid-template-columns:1fr;gap:12px;margin-top:12px;}
.card{position:relative;overflow:hidden;background:__CARD__;border:1px solid __BORDER__;border-radius:var(--r);
  padding:14px 16px;box-shadow:var(--sh);transition:transform .15s ease,box-shadow .15s ease;}
.card:hover{transform:translateY(-2px);box-shadow:0 2px 4px rgba(16,38,30,.05),0 14px 28px -10px rgba(16,38,30,.2);}
.card::before{content:"";position:absolute;left:0;top:0;right:0;height:3px;
  background:linear-gradient(90deg,__ACCENT__,var(--acc2));opacity:.85;}
.card .k{font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;color:__MUTED__;font-weight:600;}
.card .v{font-size:clamp(1.25rem,1.1rem + .9vw,1.7rem);font-weight:650;color:__TEXT__;margin-top:4px;line-height:1.15;
  overflow-wrap:anywhere;font-variant-numeric:tabular-nums;letter-spacing:-.02em;}
.card .v.sm{font-size:1rem;letter-spacing:-.005em;}
.card .v.ok{color:__MUTED__;font-weight:500;}
.card .d{font-size:.8rem;color:__TEXT__;margin-top:7px;line-height:1.55;overflow-wrap:anywhere;}
.card .d b{color:__MUTED__;font-weight:600;}
.card.alert{border-left:4px solid #ef4444;}
.card.alert::before{background:linear-gradient(90deg,#ef4444,#f59e0b);}
.mt{width:100%;border-collapse:separate;border-spacing:0;font-size:.8rem;margin-top:10px;}
.mt th{text-align:left;font-size:.63rem;text-transform:uppercase;letter-spacing:.08em;color:__MUTED__;
  font-weight:600;padding:6px 12px 8px 0;border-bottom:1px solid __BORDER__;position:sticky;top:0;background:__CARD__;}
.mt td{padding:8px 12px 8px 0;color:__TEXT__;border-bottom:1px solid __BORDER__;font-variant-numeric:tabular-nums;white-space:nowrap;}
.mt tr:hover td{background:__SOFT__;}
.mt tr:last-child td{border-bottom:none;}
.mt .dot,.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;}
.mt td .wrap{white-space:normal;display:inline-block;min-width:240px;}
.tblwrap{max-height:240px;overflow:auto;border-radius:10px;}
.tblwrap::-webkit-scrollbar{width:6px;height:6px}.tblwrap::-webkit-scrollbar-thumb{background:__BORDER__;border-radius:9px}
.verdict{background:linear-gradient(90deg,rgba(16,185,129,.10),__CARD__ 55%);border:1px solid __BORDER__;
  border-left:4px solid #10b981;border-radius:var(--r);padding:14px 18px;margin:8px 0 4px;box-shadow:var(--sh);}
.verdict.warn{border-left-color:#f59e0b;background:linear-gradient(90deg,rgba(245,158,11,.12),__CARD__ 55%);}
.verdict.bad{border-left-color:#ef4444;background:linear-gradient(90deg,rgba(239,68,68,.10),__CARD__ 55%);}
.verdict b{color:__TEXT__;font-size:.98rem;font-weight:650;}
.verdict .d{color:__MUTED__;font-size:.84rem;margin-top:4px;line-height:1.55;}
.rec{font-size:.76rem;color:__MUTED__;line-height:1.55;margin-top:6px;padding:6px 10px;
  border-left:3px solid __ACCENT__;background:__SOFT__;border-radius:0 8px 8px 0;}
.rec b{color:__TEXT__;font-weight:600;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;}
.chip{background:__CARD__;border:1px solid __BORDER__;border-radius:999px;padding:6px 13px;font-size:.77rem;
  color:__TEXT__;max-width:100%;overflow-wrap:anywhere;box-shadow:0 1px 2px rgba(16,38,30,.04);}
.chip b{color:__MUTED__;font-weight:600;margin-right:7px;font-size:.64rem;text-transform:uppercase;letter-spacing:.07em;}
.empty{background:radial-gradient(600px 300px at 50% 0%,#12303f,#0b1a24);border:1px dashed rgba(255,255,255,.18);
  border-radius:var(--r);color:#a9bfcb;display:flex;align-items:center;justify-content:center;min-height:clamp(220px,40vw,380px);
  text-align:center;padding:2rem;font-size:.92rem;line-height:1.6;}
.sev{display:inline-block;padding:2px 11px;border-radius:999px;font-size:.7rem;font-weight:700;letter-spacing:.03em;}
.sev.Critical{background:#fde2e2;color:#b42318;}
.sev.Warning{background:#fff1d6;color:#a15c00;}
.alertcard{background:__CARD__;border:1px solid __BORDER__;border-left:4px solid #f59e0b;border-radius:14px;
  padding:12px 16px;margin-bottom:10px;box-shadow:var(--sh);}
.alertcard.Critical{border-left-color:#ef4444;}
.alertcard .ttl2{color:__TEXT__;font-size:.95rem;font-weight:650;margin-top:7px;}
.alertcard .m{color:__TEXT__;font-size:.88rem;margin-top:4px;}
.alertcard .t{color:__MUTED__;font-size:.74rem;}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.6rem;font-weight:700;
  letter-spacing:.07em;color:#fff;margin-left:8px;vertical-align:middle;}
.mstat{font-weight:600;}.mstat.alert{color:#b42318;}.mstat.watch{color:#a15c00;}
.legend{display:flex;gap:8px 10px;flex-wrap:wrap;margin:10px 0 2px;font-size:.74rem;color:__MUTED__;}
.legend span{background:__CARD__;border:1px solid __BORDER__;border-radius:999px;padding:4px 11px;}
.legend span i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;}
[data-testid="stMain"] img{border-radius:var(--r);box-shadow:var(--sh);}
[data-testid="stMain"] h3{font-size:1rem !important;font-weight:650 !important;color:__TEXT__;letter-spacing:-.01em;}
[data-testid="stMain"] button{border-radius:12px;border:1px solid __BORDER__;box-shadow:var(--sh);
  background:__CARD__;transition:transform .15s ease,border-color .15s ease;}
[data-testid="stMain"] button:hover{border-color:__ACCENT__;transform:translateY(-1px);}
[data-testid="stMain"] button p{font-size:.85rem;font-weight:500;color:__TEXT__;}
[data-testid="stTabs"] [data-baseweb="tab"]{font-weight:600;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:__ACCENT__;}

.st-key-mbar{margin:-.2rem 0 .6rem;}
.st-key-mbar [data-testid="stHorizontalBlock"]{flex-direction:row !important;flex-wrap:nowrap !important;gap:.5rem;}
.st-key-mbar [data-testid="stColumn"],.st-key-mbar [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;width:auto !important;}
.st-key-m_start button{background:linear-gradient(135deg,__ACCENT__,var(--acc2)) !important;border-color:transparent !important;}
.st-key-m_start button p{color:#fff !important;font-weight:600;}
.st-key-m_stop button:not(:disabled) p{color:#b42318 !important;}
.st-key-mbar button:disabled{opacity:.45;}
@media(min-width:992px){.st-key-mbar{display:none;}}
/* large screens / TV */
@media(min-width:1700px){.stApp{font-size:16px;}.block-container{max-width:1800px;}}
/* tablet */
@media(max-width:991px){
  .block-container{padding:3.4rem .9rem 2rem;}
  .topbar h1{font-size:.92rem;}
}
/* phone */
@media(max-width:700px){
  .grid4,.grid5{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}
  .grid3{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}
  .grid3 .card:last-child,.grid5 .card:last-child{grid-column:1 / -1;}
  .grid2{grid-template-columns:1fr;gap:8px;}
  .mt td{white-space:normal;}.mt td .wrap{min-width:140px;}
  .card{padding:11px 12px;}.card .v.sm{font-size:.9rem;}
  .topbar{padding:10px 12px;gap:8px;}.topbar .logo{width:40px;height:40px;border-radius:11px;}
  .topbar h1{font-size:.8rem;}.topbar .sub{font-size:.7rem;}
  .pill{padding:4px 10px;font-size:.7rem;}.chip{font-size:.72rem;padding:5px 10px;}
  .empty{padding:1.2rem;font-size:.85rem;}.legend{font-size:.7rem;}
  .verdict{padding:12px 14px;}
}
/* very small phones */
@media(max-width:380px){
  .grid4,.grid5,.grid3{grid-template-columns:1fr;}
  .topbar .ttl{gap:8px;}
}
/* touch devices: bigger tap targets, no hover jumps */
@media(pointer:coarse){
  [data-testid="stMain"] button,section[data-testid="stSidebar"] button{min-height:2.8rem;}
  .card:hover,[data-testid="stMain"] button:hover{transform:none;}
}
/* landscape phones */
@media(max-height:480px) and (orientation:landscape){.block-container{padding-top:2.6rem;}.empty{min-height:180px;}}
/* notches / safe areas */
@supports(padding:max(0px)){.block-container{padding-left:max(.9rem,env(safe-area-inset-left));padding-right:max(.9rem,env(safe-area-inset-right));padding-bottom:max(2rem,env(safe-area-inset-bottom));}}
@media(prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important;}}
</style>
"""
