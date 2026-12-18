"""Preserve the original query in source and present a compact record to the LLM.
Only explicit single-field questions with a fixed output format are aliased.
Full Archive decides which row (if any) to select, including date and ambiguity checks.
"""
import re
import rawfocus
from rawfocus import block
ENTRY=re.compile(r"группа\s*№?\s*(\d+)\s*[-–—:]\s*зал\s*№?\s*(\d+)\s*[,;]\s*начало\s+в\s+(\d\d?:\d\d)\.?",re.I)
ROOM=re.compile(r"в каком зале (?:занимается )?группа\s*№?\s*(\d+)( на этой неделе)?\?\s*только (?:цифра|номер|число)\.?",re.I)
TIME=re.compile(r"(?:назови )?время начала занятия группы\s*№?\s*(\d+)(?: в [а-яё]+)?[.?]\s*только время\.?",re.I)
def compact(s):
    parts=s.splitlines()
    if len(parts) not in (2,3):return s
    heading=parts[0] if len(parts)==3 else ''
    record=ENTRY.fullmatch(parts[-2])
    room=ROOM.fullmatch(parts[-1]);time=TIME.fullmatch(parts[-1])
    if not record or not (room or time) or record[1]!=(room or time)[1]:return s
    if room and room[2] and not re.fullmatch(r"неделя \d+[.:]?",heading,re.I):return s
    if time and ' в ' in parts[-1].lower() and not rawfocus.DAY.search(parts[-1].lower()):return s
    if not rawfocus.compatible(parts[-1],heading):return s
    group,hall,clock=record.groups()
    week=re.fullmatch(r"неделя\s+(\d+)[.:]?",heading,re.I)
    if week:heading='Н'+week[1]
    if heading.startswith('Расписание на '):heading=heading[14:].rstrip('.')
    if clock.endswith(':00'):clock=clock[:-3]+'ч'
    msg=f'гр{group} зал{hall} {clock}' 
    return '\n'.join(x for x in (heading,msg,'Зал?' if room else 'Время?') if x)

# Local retrieval for short, one-fact reading questions only.
def terms(s):
    ignore={'одним','словом','ответь','только','кратко','одной','слово','словами','какой','какая','какое','какие','каком','назови','тексте','текста','вопрос','ответ','предложении'}
    return {x[:5] for x in re.findall('[а-яё]{5,}',s.lower()) if x not in ignore}
def excerpt(text):
    src,sep,q=text.strip().rpartition('\n')
    if not sep or len(src)<200 or q.count('?')!=1 or len(q)>140:return None
    if not re.search(r'(?i)одним словом|только название|одно слово',q):return None
    if not re.match(r'(?i)^(что|кто|како\w*|как называется|где|какая|какие)\b',q):return None
    if re.search(r'(?i)\b(не|ни|но|исправ\w*|вместо|ошиб\w*|кроме|однако|затем|позже|сравни\w*|иначе|перв\w*|втор\w*|последн\w*|точнее|отмен\w*)\b',src+' '+q):return None
    sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',src) if s.strip()]
    tf=terms(q)
    hit=[s for s in sentences if len(tf & terms(s))>=2]
    if len(hit)!=1 or hit[0].endswith('?') or not hit[0].endswith(('.','!')):return None
    return hit[0]+'\n'+q
class Archive(rawfocus.Archive):
    def append(self,message):
        info=super().append(message)
        if message['role']=='system' and message['content']=='Ты работаешь с конспектом уроков. Отвечай на русском только кратким ответом без пояснений и без ссылок. Не повторяй вопрос.':
            self.messages[-1]=dict(role='system',content='Кратко по-русски, без пояснений, повторов и ссылок. Зал — только номер, время — ЧЧ:ММ.')
        if info['mode'] in ('row','recall'):
            old=self.messages[-1]['content']
            new=compact(old)
            if old!=new:
                self.messages[-1]=dict(role='user',content=new)
                info['compact']=True
        elif message['role']=='user' and info['mode']=='unchanged':
            extract=excerpt(message['content'])
            if extract:
                # Keep the full original independently in self.source.
                self.messages[-1]=dict(role='user',content=extract)
                info['excerpt']=True
        return info
