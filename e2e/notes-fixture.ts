import { execFileSync } from "node:child_process";

/** Two authored exports shaped like Notion's Markdown & CSV ZIP: the second changes one
 * line, adds a page and drops the database and the picture. */
export const exportZip = (version: 1 | 2) => execFileSync("../server/.venv/bin/python", ["-c", `
import io,sys,zipfile
s='Station 0123456789abcdef0123456789abcdef'
b=io.BytesIO()
with zipfile.ZipFile(b,'w') as z:
 z.writestr(s+'.md','# Station\\n\\nFalcon has ${version === 1 ? 3 : 5} servers.\\n')
 z.writestr(s+'/Rack 11111111111111111111111111111111.md','# Rack\\n\\nThe north rack holds the servers.\\n')
 if ${version} == 1:
  z.writestr(s+'/Tasks 22222222222222222222222222222222.csv','Name,Status\\nCheck generator,Done\\n')
  z.writestr(s+'/diagram.png',b'image')
 else:
  z.writestr(s+'/Power 33333333333333333333333333333333.md','# Power\\n\\nThe generator runs on diesel.\\n')
sys.stdout.buffer.write(b.getvalue())
`]);
