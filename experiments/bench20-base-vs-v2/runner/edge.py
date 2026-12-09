import base64
import zlib
from pathlib import Path
import numpy as np

NUDGE="Your previous reasoning hit the per-turn token limit before emitting a tool call. Keep reasoning brief and emit the next tool call or deliver cover.pptx now."
NOTE="[Note: you have already cropped this page 4+ times. Use your best crop and proceed to render_slide now.]"

class Edges:
    def __init__(self,key):
        self.key=key
        self.rendered=False
        self.last_page=None
        self.same_page=0
        self.retry_used=False

    def retry(self,finish,message):
        if self.retry_used or finish!='length' or message.get('tool_calls') or (message.get('content') or '').strip():
            return False
        if not (message.get('reasoning_content') or message.get('reasoning')):return False
        self.retry_used=True
        return True

    def observe(self,name,result):
        if name.endswith('render_slide'):self.rendered=True
        if self.rendered or name!='bash':return False
        hint=False
        for op in result.get('image_ops',[]):
            if not isinstance(op,dict) or op.get('kind')!='PIL.crop':continue
            from metrics import page_match
            image=np.frombuffer(zlib.decompress(base64.b64decode(op['source_fingerprint_64x80'])),dtype=np.uint8).reshape(80,64).astype(float)
            pg=page_match(self.key,image,op['size'])
            if pg is None:
                self.last_page=None;self.same_page=0
                continue
            self.same_page=self.same_page+1 if self.last_page==pg else 1
            self.last_page=pg
            hint |= self.same_page>=4
        return hint
