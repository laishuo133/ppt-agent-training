import json,re,unicodedata
from pathlib import Path
truth=json.loads((Path(__file__).resolve().parents[1]/'eval/paper-truth.json').read_text())
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isalnum())

def content_audit(key,art):
    expected=truth[key]
    text='\n'.join(p for shape in art['editable_shapes'] for p in shape['paragraphs']) if art else ''
    compact=norm(text)
    full=norm(expected['title']) in compact
    seek=0;missing=[];ordered=True
    for name in expected['authors']:
        idx=compact.find(norm(name),seek)
        if idx<0:
            ordered=False
            if norm(name) not in compact:missing.append(name)
        else:seek=idx+len(norm(name))
    def credited(org):
        if len(norm(org))<=5:
            return bool(re.search(r'(?<![A-Za-z])'+re.escape(org)+r'(?![A-Za-z])',text,re.I))
        return norm(org) in compact
    absent=[group[0] for group in expected['affiliations'] if not any(credited(q) for q in group)]
    return dict(full_title_in_editable_text=full,all_author_names_in_order=ordered,missing_author_names=missing,missing_affiliations_in_editable_text=absent,picture_elements=len(art['pictures']) if art else 0,faithful=full and ordered and not absent)
