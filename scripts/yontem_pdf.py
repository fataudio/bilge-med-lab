"""docs/YONTEM.md -> docs/YONTEM.html (PDF baskisi icin; bu belgede gecen Markdown ogelerini destekler)."""
import html,re,pathlib
D=pathlib.Path(__file__).resolve().parent.parent/"docs";L=(D/"YONTEM.md").read_text(encoding="utf8").split("\n")
def ic(t):
    K=[];t=re.sub(r"`([^`]+)`",lambda m:K.append(m[1]) or f"\0{len(K)-1}\0",t);t=html.escape(t,quote=False)
    t=re.sub(r"\*\*(.+?)\*\*",r"<b>\1</b>",t);t=re.sub(r"\[([^\]]+)\]\((http[^)]+)\)",r'<a href="\2">\1</a>',t)
    return re.sub("\0(\\d+)\0",lambda m:"<code>"+html.escape(K[int(m[1])]).replace("_","_<wbr>").replace("/","/<wbr>")+"</code>",t)
h="";i=0
while i<len(L):
    s=L[i]
    if s.startswith("```"):
        j=L.index("```",i+1);h+="<pre>"+html.escape("\n".join(L[i+1:j]))+"</pre>";i=j+1
    elif m:=re.match(r"(#+) (.*)",s): n=len(m[1]);h+=f"<h{n}>{ic(m[2])}</h{n}>";i+=1
    elif m:=re.match(r"!\[([^\]]*)\]\(([^)]+)\)$",s): h+=f'<figure><img src="{m[2]}" alt="{html.escape(m[1])}"><figcaption>{ic(L[i+2])}</figcaption></figure>';i+=3  # sekil ve altindaki aciklama
    elif s.startswith("|"):
        R=[]
        while i<len(L) and L[i].startswith("|"): R.append([ic(x.strip()) for x in L[i].strip("|").split("|")]);i+=1
        sat=lambda r,t:"<tr>"+"".join(f"<{t}>{x}</{t}>" for x in r)+"</tr>"
        h+=f'<table class="k{len(R[0])}{" kisa" if len(R)<11 else ""}"><thead>{sat(R[0],"th")}</thead><tbody>'+"".join(sat(r,"td") for r in R[2:])+"</tbody></table>"
    elif re.match(r"(- |\d+\. )",s):
        t="ul" if s[0]=="-" else "ol";h+=f"<{t}>"
        while i<len(L) and re.match(r"(- |\d+\. )",L[i]): h+="<li>"+ic(re.sub(r"^(- |\d+\. )","",L[i]))+"</li>";i+=1
        h+=f"</{t}>"
    elif s.strip(): h+=f"<p{' class=ara' if re.fullmatch(r'[*]{2}[^*]+[*]{2}',s) else ''}>{ic(s)}</p>";i+=1
    else: i+=1
C="""@page{size:A4;margin:18mm 20mm}body{font:11pt/1.5 "Helvetica Neue",Arial,sans-serif;color:#1a1a1a;margin:0}h1{font-size:25pt;line-height:1.15;letter-spacing:-.02em;margin:0 0 6pt}h1+p{color:#555;font-size:10.5pt;border-bottom:2px solid #1f5fa8;padding-bottom:10pt}h2{font-size:16pt;color:#1f5fa8;margin:20pt 0 6pt}h3{font-size:12.5pt;margin:14pt 0 4pt}h1,h2,h3{break-after:avoid}p{margin:0 0 8pt;orphans:3;widows:3}ul,ol{margin:0 0 9pt;padding-left:18pt}li{margin:0 0 4pt;break-inside:avoid}a{color:#1f5fa8;text-decoration:none}code{font:9.5pt Menlo,monospace}pre{font:9pt/1.5 Menlo,monospace;background:#f3f6fa;padding:9pt 11pt;white-space:pre-wrap;break-inside:avoid;margin:0 0 10pt}table{border-collapse:collapse;width:100%;font-size:9.5pt;line-height:1.4;margin:6pt 0 12pt}thead{display:table-header-group}tr{break-inside:avoid}th{text-align:left;background:#eaf1f9}th,td{padding:5pt 6pt;border-bottom:.6pt solid #c9d2dc;vertical-align:top}.k2 td:first-child{width:36%}.k5 td{overflow-wrap:break-word}td code{font-size:8.5pt}.kisa{break-inside:avoid}.ara{break-after:avoid}figure{margin:10pt 0 14pt;break-inside:avoid}img{display:block;width:100%}figcaption{font-size:9.5pt;line-height:1.4;color:#444;margin-top:5pt}"""
(D/"YONTEM.html").write_text(f'<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Yöntem: BİLGE’yi tıpta nasıl sınadık?</title><style>{C}</style></head><body>{h}</body></html>',encoding="utf8")
