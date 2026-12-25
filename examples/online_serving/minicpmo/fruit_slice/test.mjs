// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict'
import test from 'node:test'
import {Round, ROUND, BOMB, fruitNames, intersects} from './web/engine.mjs'
import {parseCall, RealtimePlayer, sessionConfig} from './web/realtime.mjs'
import {replay} from './web/recording.mjs'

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
  const config = sessionConfig('model','等待语音指定水果',true)
  assert.deepEqual(config.tools.map(t => t.name), ['set_target'])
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

test('the voice session cannot cut fruit or see the board, and a manual switch drops old replies', () => {
  const p = new RealtimePlayer({task:'', onCall:()=>assert.fail('cut while listening')})
  const sent = []
  p.send = msg => sent.push(msg)
  p.socket = {bufferedAmount:0, close(){}, onmessage:()=>assert.fail('old callback')}
  p.observe()
  assert(!('video_frames' in sent[0]))
  p.receive({type:'response.function_call_arguments.done', name:'slice_fruit', call_id:'c1', arguments:'{"id":7}'})
  assert.equal(JSON.parse(sent[1].item.output).error,'awaiting_target')
  const old = p.socket
  p.connect = () => {}
  p.changeTask('只切草莓')
  assert.equal(old.onmessage,null)
  assert.equal(p.task,'只切草莓')
  assert(!p.listening)
  assert.equal(p.seen.size,0)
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

test('real replay retains the captured score in landscape and portrait', () => {
  assert(replay.calls.length > 0)
  for (const [w,h,fps] of [[1280,720,60],[390,844,30],[820,700,12]]) {
    const r = new Round('demo',-1,f=>assert.equal(f.kind, replay.target), replay)
    while (r.elapsed < ROUND) r.step(1/fps,w,h)
    assert.equal(r.score,replay.score)
    assert.equal(r.hits,replay.calls.filter(c=>c.hit).length)
  }
})
