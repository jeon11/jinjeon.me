function entries(files){
  return Object.entries(files).map(([path,m])=>({...m.frontmatter,slug:path.split('/').pop().slice(0,-3),Content:m.Content,headings:m.getHeadings()})).filter(x=>!x.draft).sort((a,b)=>(a.order??99)-(b.order??99))
}
export const projects=Object.entries(import.meta.glob('./studies/*.json',{eager:true,import:'default'})).map(([path,x])=>({...x,slug:path.split('/').pop().slice(0,-5)})).filter(x=>x.published===true).sort((a,b)=>a.order-b.order)
export const posts=entries(import.meta.glob('./posts/*.md',{eager:true}))
