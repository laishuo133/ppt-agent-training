"""Workspace-local DSH tools. Deny privileged and external side effects explicitly."""
import json
import shlex
import tempfile
from pathlib import Path

class ExtraTools:
    disabled={
        'ask_user_question':'Interactive user input is unavailable in unattended evaluation.',
        'subagent':'No delegation in this isolated single-model session.',
        'subagent_fork':'No delegation in this isolated single-model session.',
        'workflow':'Workflow execution and delegation are disabled in this sandbox.',
        'send_message':'Messaging is disabled for this isolated session.',
        'wait_agent':'No subagents are active.',
        'schedule_create':'Persistent schedules are disabled.',
        'schedule_edit':'Persistent schedules are disabled.',
        'schedule_view':'No such schedule in this workspace.',
        'skill':'No additional skills are mounted in this workspace.',
        'job_kill':'No matching background job.',
        'job_output':'No matching background job.',
        'read_mcp_resource':'No resource URI is published by this workspace.',
    }
    supported=set(disabled)|set('working_directory read write edit glob grep present todo_write create_goal get_goal update_goal job_list list_agents list_subagent_models list_mcp_resources list_mcp_resource_templates schedule_list load_workspace_dependencies plugin_manager'.split())
    def __init__(self,work,bash):
        self.work=work.resolve()
        self.bash=bash
        self.state_path=work.parent/'extra-state.json'
        self.state=dict(cwd='.',todos=[],goal=None,presented=[])
    def path(self,value):
        p=(self.work/self.state['cwd']/value).resolve()
        if not p.is_relative_to(self.work):raise ValueError('Outside task workspace')
        return p
    def relative(self,p):
        return str(p.relative_to(self.work))
    def persist(self):
        tmp=self.state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state,ensure_ascii=False))
        tmp.replace(self.state_path)
    def restore(self):
        if self.state_path.exists():self.state=json.loads(self.state_path.read_text())
    def call(self,n,a,ground):
        if n in self.disabled:return dict(error=self.disabled[n])
        if n=='working_directory':
            p=self.path(a.get('cd','.'))
            if not p.is_dir():raise NotADirectoryError(a['cd'])
            self.state['cwd']=self.relative(p)
            self.persist()
            return dict(cwd=str(p))
        if n in ('read','edit','write'):
            p=self.path(a['file_path'])
            if p.exists() and not p.is_file():raise ValueError('Expected regular file')
            if n=='read':
                if p.stat().st_size>16<<20:raise ValueError('File too large for text reader')
                lines=p.read_text().splitlines()
                offset=max(0,int(a.get('offset',1))-1)
                limit=max(0,min(2000,int(a.get('limit',2000))))
                return dict(total_lines=len(lines),text='\n'.join(f'{i+1}: {line}' for i,line in enumerate(lines[offset:offset+limit],offset))[:16000])
            if n=='edit':
                old=a['old_string']
                content=p.read_text()
                count=content.count(old)
                if not old or not count or (count>1 and not a.get('replace_all')):
                    raise ValueError('Specify a nonempty unique match or use replace_all.')
                content=content.replace(old,a['new_string'])
            else:content=a['content']
            p.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=p.parent,delete=False,mode='w',encoding='utf-8') as f:
                f.write(content)
            Path(f.name).replace(p)
            return dict(path=self.relative(p),bytes=p.stat().st_size)
        if n in ('glob','grep'):
            p=self.path(a.get('path','.'))
            cmd=[str(Path(__file__).parent/'hooks/rg'),'--hidden','--no-ignore','--no-config','--color','never']
            if n=='glob':cmd.extend(['--files','-g',a['pattern']])
            else:
                if a.get('include'):cmd.extend(['-g',a['include']])
                cmd.extend(['-H','-n','-e',a['pattern']])
            cmd.extend(['--',self.relative(p)])
            result,_=self.bash(self.work,dict(command=shlex.join(cmd)),ground)
            if result['exit'] not in (0,1):raise ValueError(result['stdout'][:500])
            lines=result['stdout'].splitlines()
            if n=='glob':
                lines.sort(key=lambda x:(self.work/x).lstat().st_mtime,reverse=True)
            return dict(matches=lines[:100 if n=='glob' else 250],total=len(lines))
        if n=='present':
            files=[]
            for item in a['files']:
                p=self.path(item['path'])
                if not p.is_file():raise FileNotFoundError(item['path'])
                files.append(dict(path=self.relative(p),size=p.stat().st_size))
            if not 1<=len(files)<=4:raise ValueError('Expected 1 to 4 files')
            self.state['presented'].extend(files)
            self.persist()
            return dict(presented=files)
        if n=='todo_write':
            self.state['todos']=a['todos']
            self.persist()
            return dict(todos=a['todos'])
        if n in ('create_goal','get_goal','update_goal'):
            goal=self.state['goal']
            if n=='create_goal':
                if goal and goal['status']=='active':raise ValueError('Goal already active')
                goal=dict(id='local-1',objective=a['objective'],revision=1,status='active')
            if n=='update_goal':
                if not goal or (goal['id'],goal['revision'])!=(a['goal_id'],a['revision']):raise ValueError('Unknown goal or stale revision')
                if a['action'] not in ('complete','blocked'):raise ValueError('User instruction required')
                goal.update(status=a['action'],revision=goal['revision']+1)
            self.state['goal']=goal
            self.persist()
            return dict(goal=goal)
        if n=='plugin_manager':
            if a['action']=='list_plugins':return dict(plugins=['officecli_ppt'])
            if a['action'] in ('list_bundles','list_version_exemptions'):return dict(items=[])
            return dict(error='Plugin mutations disabled by sandbox policy.')
        if n=='load_workspace_dependencies':
            return dict(python=str(Path(__file__).parent/'.task-python/bin/python3'),bin=str(Path(__file__).parent/'bin'))
        field={'job_list':'jobs','list_agents':'agents','list_subagent_models':'models','list_mcp_resources':'resources','list_mcp_resource_templates':'resourceTemplates','schedule_list':'schedules'}[n]
        return {field:[]}
