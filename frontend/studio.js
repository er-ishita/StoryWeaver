const byId = id => document.getElementById(id);
const icons = {
  book: 'M2 5Q7 4 12 8V21Q7 17 2 18ZM22 9V18Q17 17 12 21V8M18 1Q18 6 23 6Q18 6 18 11Q18 6 13 6Q18 6 18 1ZM5 9L9 11M5 13L9 15',
  history: 'M3 12a9 9 0 1 0 2-6L3 8M3 3v5h5M12 7v5l4 2',
  plus: 'M12 4v16M4 12h16', close: 'M5 5l14 14M5 19L19 5',
  dice: 'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM8 8h.2M16 8h.2M12 12h.2M8 16h.2M16 16h.2',
  spark: 'M10 4Q10 13 2 13Q10 13 10 22Q10 13 18 13Q10 13 10 4ZM19 2v6M16 5h6M4 3v4M2 5h4',
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  pin: 'M12 22S4 15 4 10a8 8 0 1 1 16 0c0 5-8 12-8 12ZM15 10a3 3 0 1 1-6 0a3 3 0 1 1 6 0',
  user: 'M16 8a4 4 0 1 1-8 0a4 4 0 1 1 8 0M5 21v-2q0-5 7-5t7 5v2',
  users: 'M13 8a4 4 0 1 1-8 0a4 4 0 1 1 8 0M2 21v-2q0-5 7-5t7 5v2M17 4q6 4 0 8M19 15q3 1 3 6',
  heart: 'M12 21L3 12C-2 5 7 0 12 7C17 0 26 5 21 12Z',
  lock: 'M5 10h14v11H5ZM8 10V7a4 4 0 1 1 8 0v3M12 14v3',
  copy: 'M9 9h12v12H9zM15 6V3H3v12h3', download: 'M12 3v12M7 10l5 5 5-5M3 16v5h18v-5'
};
document.querySelectorAll('[data-icon]').forEach(node => {
  node.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${icons[node.dataset.icon]}"/></svg>`;
});

const form = byId('form');
const inspirations = [
  ['A letter addressed to me arrives thirty years early. My brother recognizes the handwriting.', 'Seaside post office', 'June', 'Finn', 'anxious'],
  ['My best friend and I finally hear our song on the radio during the drive home.', 'Night bus', 'Nora', 'Eli', 'happy'],
  ['I found two tickets to the movie Dad and I never got to see.', 'Old cinema', 'Ira', 'Noor', 'grief'],
  ['My teammate took credit for the robot I spent all summer building.', 'Science fair', 'Kai', 'Ava', 'angry'],
  ['My sister and I must finish packing the last room before the moving truck arrives.', 'Family home', 'Sol', 'Rae', 'tired'],
  ['Only one person came to my last performance before the theater closed.', 'Town theater', 'Maya', 'Lou', 'sad']
];
let current, demo, timer, lastIdea = -1;
const create = (tag, text, style) => {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (style) node.className = style;
  return node;
};
const counter = () => byId('counter').textContent = `${byId('premise').value.length}/320`;
const toast = text => {
  clearTimeout(timer);
  byId('toast').textContent = text;
  timer = setTimeout(() => byId('toast').textContent = '', 3000);
};
const capitalize = text => text.charAt(0).toUpperCase() + text.slice(1);
function updateShots() {
  const guided = form.elements.mode.value === 'guided';
  byId('shots').hidden = !guided;
  byId('action').textContent = guided ? 'Generate dialogue' : 'Generate story';
  document.querySelectorAll('.shot').forEach((input, index) => {
    input.disabled = !guided || index >= Number(form.elements.count.value);
    input.parentElement.hidden = input.disabled;
  });
}
for (let number = 1; number <= 5; number++) {
  const label = create('label', `Panel ${number} action`);
  const input = create('input', '', 'shot');
  input.placeholder = 'Describe what happens';
  input.required = true;
  input.maxLength = 180;
  label.append(input);
  byId('shots').append(label);
}
function populate(item, useShots = false) {
  byId('premise').value = item.premise;
  byId('scene').value = item.scene;
  [byId('first').value, byId('second').value] = item.cast;
  byId('emotion').value = item.emotion;
  form.elements.count.value = String(item.panels?.length || 4);
  form.elements.mode.value = useShots ? 'guided' : 'free';
  document.querySelectorAll('.shot').forEach((input, index) => input.value = item.shots?.[index] || '');
  byId('message').textContent = '';
  counter();
  updateShots();
}
function display(story) {
  current = story;
  byId('tag').textContent = story === demo ? 'Sample story' : `${story.emotion} · ${story.panels.length} panels`;
  byId('title').textContent = story === demo ? 'The Last String' : story.cast.join(' & ');
  byId('location').textContent = capitalize(story.scene);
  byId('names').textContent = story === demo ? story.cast.join(' & ') : (story.shots ? 'Storyboard' : 'Free story');
  byId('panels').replaceChildren(...story.panels.map(panel => {
    const card = create('article');
    const heading = create('div', `Panel ${String(panel.panel).padStart(2, '0')}`, 'row');
    heading.append(create('span', panel.emotion_beat, 'badge'));
    const speech = create('div', '', 'speech');
    const speaker = create('div', panel.speaker, 'speaker');
    speaker.prepend(create('span', panel.speaker[0].toUpperCase(), 'avatar'));
    speech.append(speaker, create('blockquote', `“${panel.dialogue}”`));
    card.append(heading, create('p', panel.visual), speech);
    return card;
  }));
}
async function request(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Could not load story.');
  return result;
}
form.onchange = updateShots;
byId('premise').oninput = counter;
byId('new').onclick = () => {
  populate({premise:'', scene:'', cast:['',''], emotion:'anxious'});
  byId('premise').focus();
};
byId('inspire').onclick = () => {
  lastIdea = (lastIdea + 1 + Math.floor(Math.random() * (inspirations.length - 1))) % inspirations.length;
  const [premise, scene, first, second, emotion] = inspirations[lastIdea];
  populate({premise, scene, cast:[first, second], emotion});
};
form.onsubmit = async event => {
  event.preventDefault();
  const brief = {premise:byId('premise').value.replace(/\s+/g, ' '), scene:byId('scene').value,
    cast:[byId('first').value,byId('second').value], emotion:byId('emotion').value, count:Number(form.elements.count.value)};
  if (form.elements.mode.value === 'guided') brief.shots = [...document.querySelectorAll('.shot:enabled')].map(input => input.value);
  const controls = ['inputs', 'new', 'inspire', 'library'].map(byId);
  controls.forEach(control => control.disabled = true);
  byId('action').textContent = 'Writing panels…';
  byId('message').textContent = 'Generating on your device. The first run may take a minute.';
  try {
    display(await request('/api/generate', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(brief)}));
    byId('message').textContent = '';
    byId('preview').scrollIntoView({behavior:'smooth', block:'nearest'});
    toast('Story saved to history');
  } catch (error) {
    byId('message').textContent = error.message;
  } finally {
    controls.forEach(control => control.disabled = false);
    updateShots();
  }
};
byId('copy').onclick = async () => {
  const text = current.panels.map(panel => `Panel ${panel.panel} · ${panel.emotion_beat}\n${panel.visual}\n${panel.speaker}: ${panel.dialogue}`).join('\n\n');
  try { await navigator.clipboard.writeText(`${current.scene}\n\n${text}`); toast('Script copied'); }
  catch { toast('Clipboard unavailable. Try Export JSON.'); }
};
byId('download').onclick = () => {
  const link = create('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(current, null, 2)], {type:'application/json'}));
  link.download = `story-${current._meta.seed ?? 'sample'}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
byId('close').onclick = () => byId('history').close();
byId('library').onclick = async () => {
  const list = byId('entries');
  list.textContent = 'Loading stories…';
  byId('history').showModal();
  try {
    const stories = await request('/api/history');
    list.textContent = stories.length ? '' : 'Your generated stories will appear here.';
    for (const item of [...stories, demo]) {
      const button = create('button', item.premise);
      button.append(create('small', `${item === demo ? 'Sample · ' : ''}${item.cast.join(' & ')} · ${item.scene} · ${item.panels.length} panels`));
      button.onclick = () => { populate(item, item !== demo && !!item.shots); display(item); byId('history').close(); };
      list.append(button);
    }
  } catch { list.textContent = 'Could not load history.'; }
};
request('/demo.json').then(story => {
  demo = story;
  const dialogue = ['That was my only spare.', 'Mine’s a little smaller. Want to try?', 'Stay where I can see you, okay?', 'I didn’t miss a note.'];
  demo.panels.forEach((panel, index) => panel.dialogue = dialogue[index]);
  demo._meta = {mode:'Edited sample', panel_count:4};
  populate(demo);
  display(demo);
}).catch(() => byId('message').textContent = 'Sample unavailable. Start the local StoryWeaver server and reload.');
