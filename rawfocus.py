"""Conservative, extractive lookup on numbered group schedules.
Only exact source lines are presented. No answers, model output, or dates are predicted.
"""
import re
ROW=re.compile(r"(?i)группа\s*№?\s*([0-9]+)\s*[-–—:]\s*зал\s*№?\s*[0-9]+\s*[,;]\s*начало\s+в\s+(?:[01]?[0-9]|2[0-3]):[0-5][0-9][.]?")
GROUP=re.compile(r"(?i)\bгрупп(?:а|ы|е|у|ой)\s*№?\s*([0-9]+)\b")
FIELD=re.compile(r"(?i)\b(?:в\s+каком\s+зале|какой\s+зал|номер\s+зала|во\s+сколько|время\s+начала|когда\s+начинается|где\s+занимается)\b")
SCOPE=re.compile(r"(?i)^(?:неделя\s+\d+|расписание(?:\s+на\s+[а-яё]+)?)[.:]?$")
SCHEDULE=re.compile(r"(?i)\b(?:групп\w*|расписани\w*|зал\w*|начал\w*\s+(?:занят\w*|урок\w*|трениров\w*)|врем\w*|занят\w*|недел\w*\s+\d+|сколько|таблиц\w*|перенос\w*|друг\w*|остальн\w*)\b")
COMPLEX=re.compile(r"(?i)\b(?:всех|все|ещ[её]|кроме|тоже|сравни\w*|обе\w*|друг\w*|остальн\w*|сосед\w*|список|таблиц\w*|последн\w*|перенос\w*|раньше|позже|также|сколько\s+групп)\b")
DAY=re.compile(r"(?i)\b(понедельник|вторник|сред|четверг|пятниц|суббот|воскресень)[а-яё]*\b")
def compatible(question,header):
    # An explicit weekday cannot be inferred from a timetable without a day.
    days=set(DAY.findall(question.lower()))
    return not days or days==set(DAY.findall(header.lower()))
def lookup(q):
    keys=GROUP.findall(q)
    if len(keys)!=1 or not FIELD.search(q) or COMPLEX.search(q):return None
    if re.search(r'\d',GROUP.sub('',q)) or q.count('?')>1:return None
    return keys[0]
def block(text):
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    if len(lines)<4:return None
    header=lines.pop(0) if SCOPE.fullmatch(lines[0]) else ''
    question=lines.pop()
    if len(lines)<3:return None
    rows={}
    for line in lines:
        row=ROW.fullmatch(line)
        if not row or row[1] in rows:return None
        rows[row[1]]=line
    key=lookup(question)
    if key not in rows or not compatible(question,header):return None
    return header,rows,question,key

class Archive:
    def __init__(self):
        self.source=[]
        self.messages=[]
        self.tables=[]
        self.changed=set()
    def append(self,message):
        role=message['role']
        text=message['content']
        self.source.append(message.copy())
        info=dict(mode='unchanged',available=0,selected=0)
        if role=='user':
            part=block(text)
            if part:
                header,rows,q,key=part
                self.tables.append((header,rows,key))
                text='\n'.join(s for s in (header,rows[key],q) if s)
                info.update(mode='row',available=len(rows),selected=1)
            elif self.tables and SCHEDULE.search(text):
                key=lookup(text)
                hits=[(h,t) for h,t,k in self.tables if key in t]
                refs=GROUP.findall(text)
                # Preserve an explicit room change verbatim when we already
                # have that group's unabridged row in the submitted context.
                if (len(refs)==1 and len(text.splitlines())==1 and
                    re.search(r'(?i)\bтеперь\b.*\bзал\w*\s*(?:номер|№)?\s*\d+',text) and
                    [k for h,t,k in self.tables if refs[0] in t]==refs):
                    self.changed.update(refs)
                    self.messages.append(message.copy())
                    return info
                if len(hits)==1 and compatible(text,hits[0][0]) and key not in self.changed and not any(ROW.fullmatch(s.strip()) for s in text.splitlines()):
                    h,t=hits[0]
                    text='\n'.join(s for s in (h,t[key],text) if s)
                    info.update(mode='recall',available=len(t),selected=1)
                else:
                    # Multiple matches, amendments or a broad question: restore original
                    # conversation. Never infer an earlier group or change by guessing.
                    self.messages=[m.copy() for m in self.source]
                    self.tables.clear()
                    info.update(mode='restore')
                    return info
        self.messages.append(dict(message,content=text))
        return info

