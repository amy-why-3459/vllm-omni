// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict'
import test from 'node:test'
import {Round, ROUND, BOMB, fruitNames, intersects} from './web/engine.mjs'
import {parseCall, RealtimePlayer, sessionConfig, VoicePlayback} from './web/realtime.mjs'
import {replay, voiceReplay} from './web/recording.mjs'

test('AI opens on one visible single-digit fruit matching the requested target', () => {
  const r = new Round('ai', 3, () => {})
  r.step(0, 1280, 720)
  r.step(1, 1280, 720)
  assert.equal(r.fruits.length, 1)
  const [fruit] = r.fruits
  assert(fruit.visible && fruit.id >= 1 && fruit.id <= 9)
  assert.equal(fruit.kind, 3)
  assert(!r.ids.includes(fruit.id))
})

test('off-target calls never slice, score or consume IDs, including across switches', () => {
  const sliced = []
  const r = new Round('ai', -1, f => sliced.push(f.id))
  r.fruits = fruitNames.map((name, kind) => ({kind, id:kind+10, visible:true}))
  assert.equal(r.cut(10).error, 'no_target')
  for (let target=0; target<fruitNames.length; target++) {
    r.target = target
    for (const f of r.fruits) {
      if (target === f.kind) continue
      assert.deepEqual(r.cut(f.id), {
        ok:false, error:'wrong_target', id:f.id, fruit:fruitNames[f.kind], target:fruitNames[target],
      })
    }
    assert.equal(r.fruits.length, fruitNames.length)
  }
  assert.deepEqual([r.score, r.combo, r.hits, sliced.length], [0,0,0,0])
  r.target = 0
  assert.equal(r.cut(10).fruit, '西瓜')
  r.fruits.push({id:41, kind:0, visible:true})
  r.target = 1
  assert.equal(r.cut(41).error, 'wrong_target')
  assert.deepEqual([r.score,r.combo,r.hits], [10,1,1])
  assert.equal(r.cut(11).fruit, '苹果')
  assert.deepEqual(sliced, [10,11])
})

test('count a visible target once across switches, including a cut between frames', () => {
  const r = new Round('ai', 0, () => {})
  r.next = 30
  r.fruits = [0,1,2].map(kind => ({kind,id:kind+1,flight:6,start:0,x0:.5,drift:0,apex:.4,spin:0}))
  r.step(0,1280,720)
  assert.equal(r.visibleTargets.size, 0)
  r.step(1,1280,720)
  r.target = 1
  r.step(1,1280,720)
  r.target = 0
  r.step(1,1280,720)
  assert.equal(r.visibleTargets.size, 2)
  assert.equal(r.cut(3).error, 'wrong_target')
  assert.equal(r.rejectedTargets, 1)
  r.target = 2
  assert(r.cut(3).ok)
  assert.equal(r.visibleTargets.size, 3)
  assert.equal(r.hits, 1)
})

test('single-use IDs, no duplicate hits and no late cuts', () => {
  const ids = new Set()
  const r = new Round('ai', -1, () => {})
  while (r.elapsed < ROUND) {
    r.step(.1, 960, 540)
    for (const f of r.fruits) {
      if (f.tested) continue
      assert(!ids.has(f.id) && f.id >= 1 && f.id <= 99)
      ids.add(f.id)
      f.tested = true
    }
    for (const f of [...r.fruits]) {
      if (!f.visible || f.kind === BOMB) continue
      r.target = f.kind
      assert(r.cut(f.id).ok)
      assert(!r.cut(f.id).ok)
    }
  }
  assert(ids.size > 35)
  assert(!r.cut(1).ok)
})

test('a long swipe sweeps across multiple targets, bombs break combos', () => {
  const r = new Round('hand', -1, () => {})
  r.fruits = [0,1,BOMB].map((kind,i) => ({id:i+1,x:50+i*60,y:90,r:20,kind,visible:true}))
  assert(!intersects(r.fruits[0], {x:5,y:90}, {x:5,y:90}))
  r.swipe({x:0,y:90},{x:135,y:90})
  assert.equal(r.score,22)
  assert.equal(r.combo,2)
  assert(!r.cut(3).ok)
  r.swipe({x:160,y:90},{x:200,y:90})
  assert.equal(r.combo,0)
  assert.equal(r.score,0)
})

test('tools are fixed at creation, validate arguments and settle only once', () => {
  const config = sessionConfig('model','只切苹果')
  assert.equal(config.tools[0].name,'slice_fruit')
  assert.equal(config.tools.length,1)
  assert.equal(config.extra_body.slot_protocol,true)
  assert.equal(config.extra_body.force_listen_count, ROUND)
  assert(config.instructions.includes('只切苹果'))
  const item = {type:'function_call',call_id:'fc_1',name:'slice_fruit',arguments:'{"id":7}'}
  assert.equal(parseCall(item),7)
  for (const args of ['[]','null','oops','{"id":0}','{"id":2.1}','{"id":"7"}','{"id":100}','{"id":7,"foo":0}']) {
    assert.equal(parseCall({...item, arguments:args}),null)
  }
  const calls = [], sent = []
  const player = new RealtimePlayer({onCall:id=>{calls.push(id);return {ok:true}}})
  player.send = e => sent.push(e)
  player.receive({ ...item, type:'response.function_call_arguments.done' })
  player.receive({ type:'response.output_item.done',item })
  player.pause(true)
  player.receive({ type:'response.output_item.done',item:{...item,call_id:'fc_2'} })
  assert.deepEqual(calls,[7])
  assert.equal(sent.length,2)
  assert.equal(sent[0].item.type,'function_call_output')
  assert.equal(JSON.parse(sent[1].item.output).error,'paused')
  player.close()
})

test('voice target changes require a microphone, recent audio and a valid fruit name', () => {
  const targets = []
  const config = sessionConfig('model','',true,true)
  assert.deepEqual(config.tools.map(t => t.name), ['slice_fruit','set_target'])
  assert.deepEqual(config.modalities,['text','audio'])
  assert.equal(config.extra_body.force_listen_count, ROUND)
  const p = new RealtimePlayer({task:'', onTarget: name => targets.push(name)})
  const cmd = {name:'set_target', arguments:'{"fruit":"葡萄"}'}
  assert.equal(p.setVoiceTarget(cmd).error,'no_voice_command')
  p.stream = {}
  assert.equal(p.setVoiceTarget(cmd).error,'no_voice_command')
  p.voiceUntil = performance.now()+1000
  for (const args of ['{"fruit":"所有水果"}','{"fruit":"炸弹"}','{"fruit":"苹果","id":1}','null','oops'])
    assert(!p.setVoiceTarget({...cmd, arguments:args}).ok)
  assert.deepEqual(p.setVoiceTarget(cmd), {ok:true, target:'葡萄'})
  assert.equal(p.setVoiceTarget(cmd).error,'no_voice_command')
  assert.deepEqual(targets,['葡萄'])
})

test('speech and manual target changes keep camera, clock, call IDs and socket continuous', () => {
  const cuts = []
  const p = new RealtimePlayer({task:'', onCall:id=>{cuts.push(id);return {ok:true}}, onTarget:()=>true,
    snapshot:task=>'JPEG-'+task})
  const sent = []
  p.send = msg => sent.push(msg)
  const socket = p.socket = {bufferedAmount:0, close(){assert.fail('reconnected')}}
  p.stream = {}
  p.audio = [new Int16Array(1600).fill(3000)]
  p.observe()
  assert.deepEqual(sent[0].video_frames,['JPEG-听口令'])
  const cut = call_id=>p.receive({type:'response.function_call_arguments.done', name:'slice_fruit',call_id,arguments:'{"id":7}'})
  cut('c1')
  assert.equal(JSON.parse(sent[1].item.output).error,'awaiting_target')
  const target = {type:'response.function_call_arguments.done', name:'set_target', call_id:'c2',arguments:'{"fruit":"苹果"}'}
  p.receive(target)
  assert.equal(JSON.parse(sent[2].item.output).error,'still_speaking')
  p.observe()
  p.receive({...target,call_id:'c2-confirm'})
  p.observe()
  cut('c3')
  p.changeTask('只切草莓')
  cut('c4')
  p.observe()
  cut('c3')
  assert.deepEqual(cuts,[7])
  assert.equal(p.socket,socket)
  assert.deepEqual(sent.filter(m=>m.audio).map(m=>[m.audio_end_ms,m.video_frames[0]]),
    [[1000,'JPEG-听口令'],[2000,'JPEG-确认口令'],[3000,'JPEG-只切苹果'],[4000,'JPEG-只切草莓']])
})

test('a confirmed voice command opens one spoken turn and returns to tool-only mode', () => {
  const sent = []
  const p = new RealtimePlayer({task:'只切苹果', snapshot:goal=>goal, onTarget:()=>true,
    playback:{push(){}, clear(){}}})
  p.socket = {bufferedAmount:0}
  p.send = e => sent.push(e)
  p.stream = {}
  p.voiceUntil = performance.now()+1000
  p.observe()
  p.receive({type:'response.function_call_arguments.done',name:'set_target',call_id:'t1',arguments:'{"fruit":"西瓜"}'})
  assert.equal(sent[1].type,'conversation.item.create')
  assert.deepEqual(sent[2],{type:'session.update',session:{extra_body:{force_listen_count:0}}})
  p.observe()
  p.receive({type:'response.output_audio.delta',response_id:'r',delta:'AA=='})
  p.receive({type:'response.output_audio.done',response_id:'other'})
  p.observe()
  assert.equal(sent.filter(e=>e.type==='session.update').length,1)
  p.receive({type:'response.output_audio.done',response_id:'r'})
  p.observe()
  assert.equal(sent.at(-2).session.extra_body.force_listen_count, ROUND+3)
  assert.deepEqual(sent.at(-1).video_frames,['只切西瓜'])
})

test('PCM voice chunks queue in order and interrupted audio is never acknowledged', () => {
  const nodes=[],acks=[]
  const context = {
    currentTime:1,
    createBuffer:(_,size,rate)=>({duration:size/rate, getChannelData:()=>new Float32Array(size)}),
    createBufferSource(){
      const node={connect(){},disconnect(){},start(at){this.at=at},stop(){this.stopped=true}}
      nodes.push(node)
      return node
    },
  }
  const audio = new VoicePlayback(context)
  const e = {response_id:'r',item_id:'i',delta:Buffer.alloc(24000).toString('base64'),sample_rate_hz:24000}
  for(let i=0;i<3;i++)audio.push(e,msg=>acks.push(msg))
  assert.deepEqual(nodes.map(n=>n.at),[1,1.5,2])
  assert.equal(acks.length,0)
  nodes[0].onended()
  nodes[1].onended()
  audio.clear()
  assert.deepEqual(acks.map(m=>m.played_ms),[500,1000])
  assert.equal(nodes[2].stopped,true)
  assert.equal(nodes[2].onended,null)
})

test('the observation contains only a JPEG and one second of mono PCM', () => {
  const player = new RealtimePlayer({snapshot:()=> 'JPEG'})
  player.socket = {bufferedAmount:0}
  const sent = []
  player.send = msg => sent.push(msg)
  player.observe()
  player.pause(true)
  player.observe()
  assert.equal(sent.length,1)
  assert.deepEqual(sent[0].video_frames,['JPEG'])
  assert.equal(Buffer.from(sent[0].audio,'base64').length,32000)
  assert.equal(sent[0].audio_end_ms,1000)
  assert(!('fruits' in sent[0]))
})

test('voice replay follows both target changes and preserves rejected calls', () => {
  const hits = []
  const r = new Round('demo', -1, f => {
    assert.equal(f.kind, r.target)
    hits.push(fruitNames[f.kind])
  }, voiceReplay)
  while (r.elapsed < ROUND) r.step(1/30, 390, 844)
  assert.deepEqual(hits, [...Array(7).fill('葡萄'), ...Array(8).fill('苹果'), ...Array(7).fill('西瓜')])
  assert.equal(r.rejectedTargets, 2)
  assert.equal(r.score, voiceReplay.score)
})

test('real replay retains the captured score in landscape and portrait', () => {
  assert(replay.calls.length > 0)
  for (const [w,h,fps] of [[1280,720,60],[390,844,30],[820,700,12]]) {
    const r = new Round('demo',-1,f=>assert.equal(f.kind, replay.target), replay)
    while (r.elapsed < ROUND) r.step(1/fps,w,h)
    assert.equal(r.score,replay.score)
    assert.equal(r.hits,replay.calls.filter(c=>c.hit).length)
  }
})
