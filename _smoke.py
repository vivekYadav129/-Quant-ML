import sys, time
from streamlit.testing.v1 import AppTest

start = time.time()
at = AppTest.from_file("dashboard/app.py", default_timeout=300).run()
print(f"loaded in {time.time()-start:.1f}s")
print("exceptions:", len(at.exception))
for e in at.exception:
    print("EXC:", e.value)
print("errors:", [e.value for e in at.error])
print("warnings:", [w.value for w in at.warning][:5])
print("titles:", [t.value for t in at.title])
print("sidebar selects:", [s.label for s in at.sidebar.selectbox])
print("sidebar buttons:", [b.label for b in at.sidebar.button])
print("captions:", len(at.caption))
print("markdown blocks:", len(at.markdown))
print("metrics/headers:", [h.value for h in at.header][:12])
