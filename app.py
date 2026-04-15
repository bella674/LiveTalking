###############################################################################
#  Copyright (C) 2024 LiveTalking@lipku https://github.com/lipku/LiveTalking
#  email: lipku@foxmail.com
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################

# server.py
from flask import Flask, render_template,send_from_directory,request, jsonify
from flask_sockets import Sockets
import base64
import json
import os
#import gevent
#from gevent import pywsgi
#from geventwebsocket.handler import WebSocketHandler
import re
import numpy as np
from threading import Thread,Event
#import multiprocessing
import torch.multiprocessing as mp

from aiohttp import web
import aiohttp
import aiohttp_cors
from aiortc import RTCPeerConnection, RTCSessionDescription,RTCIceServer,RTCConfiguration
from aiortc.rtcrtpsender import RTCRtpSender
from webrtc import HumanPlayer
from basereal import BaseReal
from llm import llm_response

import argparse
import random
import shutil
import asyncio
import torch
from typing import Dict
from logger import logger
import gc
import azure.cognitiveservices.speech as speechsdk


app = Flask(__name__)
#sockets = Sockets(app)
nerfreals:Dict[int, BaseReal] = {} #sessionid:BaseReal
opt = None
model = None
avatar = None
        

#####webrtc###############################
pcs = set()

def randN(N)->int:
    '''生成长度为 N的随机数 '''
    min = pow(10, N - 1)
    max = pow(10, N)
    return random.randint(min, max - 1)

def build_nerfreal(sessionid:int)->BaseReal:
    opt.sessionid=sessionid
    if opt.model == 'wav2lip':
        from lipreal import LipReal
        nerfreal = LipReal(opt,model,avatar)
    elif opt.model == 'musetalk':
        from musereal import MuseReal
        nerfreal = MuseReal(opt,model,avatar)
    # elif opt.model == 'ernerf':
    #     from nerfreal import NeRFReal
    #     nerfreal = NeRFReal(opt,model,avatar)
    elif opt.model == 'ultralight':
        from lightreal import LightReal
        nerfreal = LightReal(opt,model,avatar)
    return nerfreal

#@app.route('/offer', methods=['POST'])
async def offer(request):
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    # if len(nerfreals) >= opt.max_session:
    #     logger.info('reach max session')
    #     return web.Response(
    #         content_type="application/json",
    #         text=json.dumps(
    #             {"code": -1, "msg": "reach max session"}
    #         ),
    #     )
    sessionid = randN(6) #len(nerfreals)
    nerfreals[sessionid] = None
    logger.info('sessionid=%d, session num=%d',sessionid,len(nerfreals))
    nerfreal = await asyncio.get_event_loop().run_in_executor(None, build_nerfreal,sessionid)
    nerfreals[sessionid] = nerfreal
    
    #ice_server = RTCIceServer(urls='stun:stun.l.google.com:19302')
    ice_server = RTCIceServer(urls='stun:stun.freeswitch.org:3478')
    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[ice_server]))
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info("Connection state is %s" % pc.connectionState)
        if pc.connectionState == "connected":
            if sessionid in nerfreals and nerfreals[sessionid]:
                nerfreals[sessionid].start_recording()
        if pc.connectionState == "failed":
            if sessionid in nerfreals and nerfreals[sessionid]:
                asyncio.get_event_loop().run_in_executor(None, nerfreals[sessionid].stop_recording)
            await pc.close()
            pcs.discard(pc)
            if sessionid in nerfreals: del nerfreals[sessionid]
        if pc.connectionState == "closed":
            if sessionid in nerfreals and nerfreals[sessionid]:
                asyncio.get_event_loop().run_in_executor(None, nerfreals[sessionid].stop_recording)
            pcs.discard(pc)
            if sessionid in nerfreals: del nerfreals[sessionid]
            # gc.collect()

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            logger.info(f"Direct WebRTC audio track received for session {sessionid}")
            asyncio.create_task(asr_process_track(track, nerfreals[sessionid]))

    player = HumanPlayer(nerfreals[sessionid])
    audio_sender = pc.addTrack(player.audio)
    video_sender = pc.addTrack(player.video)
    capabilities = RTCRtpSender.getCapabilities("video")
    preferences = list(filter(lambda x: x.name == "H264", capabilities.codecs))
    preferences += list(filter(lambda x: x.name == "VP8", capabilities.codecs))
    preferences += list(filter(lambda x: x.name == "rtx", capabilities.codecs))
    transceiver = pc.getTransceivers()[1]
    transceiver.setCodecPreferences(preferences)

    await pc.setRemoteDescription(offer)

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    #return jsonify({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})

    return web.Response(
        content_type="application/json",
        text=json.dumps(
            {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "sessionid":sessionid}
        ),
    )

async def human(request):
    try:
        params = await request.json()

        sessionid = params.get('sessionid',0)
        if params.get('interrupt'):
            nerfreals[sessionid].flush_talk()

        if params['type']=='echo':
            nerfreals[sessionid].put_msg_txt(params['text'])
        elif params['type']=='chat':
            asyncio.get_event_loop().run_in_executor(None, llm_response, params['text'],nerfreals[sessionid])                         
            #nerfreals[sessionid].put_msg_txt(res)

        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": 0, "msg":"ok"}
            ),
        )
    except Exception as e:
        logger.exception('exception:')
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": -1, "msg": str(e)}
            ),
        )

async def interrupt_talk(request):
    try:
        params = await request.json()

        sessionid = params.get('sessionid',0)
        nerfreals[sessionid].flush_talk()
        
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": 0, "msg":"ok"}
            ),
        )
    except Exception as e:
        logger.exception('exception:')
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": -1, "msg": str(e)}
            ),
        )

async def humanaudio(request):
    try:
        form= await request.post()
        sessionid = int(form.get('sessionid',0))
        fileobj = form["file"]
        filename=fileobj.filename
        filebytes=fileobj.file.read()
        nerfreals[sessionid].put_audio_file(filebytes)

        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": 0, "msg":"ok"}
            ),
        )
    except Exception as e:
        logger.exception('exception:')
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": -1, "msg": str(e)}
            ),
        )

async def set_audiotype(request):
    try:
        params = await request.json()

        sessionid = params.get('sessionid',0)    
        nerfreals[sessionid].set_custom_state(params['audiotype'],params['reinit'])

        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": 0, "msg":"ok"}
            ),
        )
    except Exception as e:
        logger.exception('exception:')
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": -1, "msg": str(e)}
            ),
        )

async def playback_record(request):
    try:
        params = await request.json()
        sessionid = params.get('sessionid', 0)
        
        filename = f"input_record_{sessionid}.wav"
        if os.path.exists(filename):
            if os.path.getsize(filename) <= 44:
                code = -1
                msg = "錄音檔為空或只有標頭 (沒有接收到麥克風聲音，請務必確認前端網頁已經將 audio: true 加入 WebRTC 推流)"
            else:
                with open(filename, "rb") as f:
                    filebytes = f.read()
                if sessionid in nerfreals and nerfreals[sessionid]:
                    # Playback the audio seamlessly
                    nerfreals[sessionid].put_audio_file(filebytes)
                code = 0
                msg = "ok"
        else:
            code = -1
            msg = "file not found"

        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": code, "msg": msg}, ensure_ascii=False
            ),
        )
    except Exception as e:
        logger.exception('exception:')
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": -1, "msg": str(e)}, ensure_ascii=False
            ),
        )

async def record(request):
    try:
        params = await request.json()

        sessionid = params.get('sessionid',0)
        if params['type']=='start_record':
            # nerfreals[sessionid].put_msg_txt(params['text'])
            nerfreals[sessionid].start_recording()
        elif params['type']=='end_record':
            nerfreals[sessionid].stop_recording()
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": 0, "msg":"ok"}
            ),
        )
    except Exception as e:
        logger.exception('exception:')
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"code": -1, "msg": str(e)}
            ),
        )

async def is_speaking(request):
    params = await request.json()

    sessionid = params.get('sessionid',0)
    return web.Response(
        content_type="application/json",
        text=json.dumps(
            {"code": 0, "data": nerfreals[sessionid].is_speaking()}
        ),
    )


async def on_shutdown(app):
    # close peer connections
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()

async def post(url,data):
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url,data=data) as response:
                return await response.text()
    except aiohttp.ClientError as e:
        logger.info(f'Error: {e}')

async def run(push_url,sessionid):
    nerfreal = await asyncio.get_event_loop().run_in_executor(None, build_nerfreal,sessionid)
    nerfreals[sessionid] = nerfreal

    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info("Connection state is %s" % pc.connectionState)
        if pc.connectionState == "connected":
            if sessionid in nerfreals and nerfreals[sessionid]:
                nerfreals[sessionid].start_recording()
        if pc.connectionState == "failed" or pc.connectionState == "closed":
            if sessionid in nerfreals and nerfreals[sessionid]:
                asyncio.get_event_loop().run_in_executor(None, nerfreals[sessionid].stop_recording)
            if pc.connectionState == "failed":
                await pc.close()
            pcs.discard(pc)

    player = HumanPlayer(nerfreals[sessionid])
    audio_sender = pc.addTrack(player.audio)
    video_sender = pc.addTrack(player.video)

    await pc.setLocalDescription(await pc.createOffer())
    answer = await post(push_url,pc.localDescription.sdp)
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer,type='answer'))

async def start_janus_push(janus_url, room_id, sessionid):
    import uuid
    import aiohttp
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.rtcrtpsender import RTCRtpSender
    
    # Initialize NeRF component
    nerfreal = await asyncio.get_event_loop().run_in_executor(None, build_nerfreal, sessionid)
    nerfreals[sessionid] = nerfreal

    # Create WebRTC PeerConnection
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info("Janus Connection state is %s" % pc.connectionState)
        if pc.connectionState == "connected":
            if sessionid in nerfreals and nerfreals[sessionid]:
                nerfreals[sessionid].start_recording()
        if pc.connectionState == "failed" or pc.connectionState == "closed":
            if sessionid in nerfreals and nerfreals[sessionid]:
                asyncio.get_event_loop().run_in_executor(None, nerfreals[sessionid].stop_recording)
            if pc.connectionState == "failed":
                await pc.close()
            pcs.discard(pc)

    player = HumanPlayer(nerfreals[sessionid])
    pc.addTrack(player.audio)
    pc.addTrack(player.video)

    # Set codec preferences
    capabilities = RTCRtpSender.getCapabilities("video")
    preferences = list(filter(lambda x: x.name == "H264", capabilities.codecs))
    preferences += list(filter(lambda x: x.name == "VP8", capabilities.codecs))
    preferences += list(filter(lambda x: x.name == "rtx", capabilities.codecs))
    transceivers = pc.getTransceivers()
    for transceiver in transceivers:
        if transceiver.kind == "video":
            transceiver.setCodecPreferences(preferences)

    async with aiohttp.ClientSession() as session:
        # 1. Create Session
        logger.info(f"Creating Janus session at {janus_url}")
        async with session.post(janus_url, json={"janus": "create", "transaction": str(uuid.uuid4())}) as resp:
            data = await resp.json()
            session_id = data["data"]["id"]
            logger.info(f"Janus session created: {session_id}")

        # 2. Attach Plugin
        plugin_url = f"{janus_url}/{session_id}"
        logger.info("Attaching to janus.plugin.videoroom")
        async with session.post(plugin_url, json={"janus": "attach", "plugin": "janus.plugin.videoroom", "transaction": str(uuid.uuid4())}) as resp:
            data = await resp.json()
            handle_id = data["data"]["id"]
            logger.info(f"Janus handle attached: {handle_id}")

        # 3. Join Room
        handle_url = f"{plugin_url}/{handle_id}"
        logger.info(f"Joining room {room_id}")
        join_payload = {
            "janus": "message",
            "transaction": str(uuid.uuid4()),
            "body": {
                "request": "join",
                "ptype": "publisher",
                "room": room_id,
                "display": "LiveTalking"
            }
        }
        async with session.post(handle_url, json=join_payload) as resp:
            await resp.json()

        # 4. Create and Send Offer
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        logger.info("Janus offer created and set as local description")
        
        publish_payload = {
            "janus": "message",
            "transaction": str(uuid.uuid4()),
            "body": {
                "request": "publish",
                "video": True,
                "audio": True
            },
            "jsep": {
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type
            }
        }
        async with session.post(handle_url, json=publish_payload) as resp:
            data = await resp.json()
            if "jsep" in data:
                logger.info("Received jsep answer synchronously from Janus")
                await pc.setRemoteDescription(RTCSessionDescription(sdp=data["jsep"]["sdp"], type=data["jsep"]["type"]))
            elif data.get("janus") == "ack":
                logger.info("Received ack from Janus, monitoring for jsep and room events...")
            else:
                logger.error(f"Unexpected response from Janus: {data}")
                return

        # Maintain session and handle events until finished
        await janus_event_handler(session, janus_url, session_id, handle_id, pc, room_id, nerfreal)

async def janus_event_handler(session, janus_url, session_id, pub_handle_id, pub_pc, room_id, nerfreal):
    import uuid
    from aiortc import RTCSessionDescription
    
    subscribed_feeds = set()
    
    # Map handle_id to (pc, type)
    handle_map = {pub_handle_id: (pub_pc, "publisher")}
    
    while True:
        try:
            async with session.get(janus_url + "/" + str(session_id), params={"maxev": 1, "longpoll": "true"}) as resp:
                if resp.status != 200:
                    await asyncio.sleep(1)
                    continue
                
                events = await resp.json()
                if not isinstance(events, list):
                    events = [events]
                
                for event in events:
                    sender = event.get("sender")
                    
                    # Handle JSEP (Answer for publisher or Offer for subscriber)
                    if "jsep" in event and sender in handle_map:
                        pc, handle_type = handle_map[sender]
                        jsep = event["jsep"]
                        if handle_type == "publisher":
                            if pc.remoteDescription is None:
                                logger.info(f"Received JSEP answer for publisher handle {sender}")
                                await pc.setRemoteDescription(RTCSessionDescription(sdp=jsep["sdp"], type=jsep["type"]))
                            else:
                                logger.debug(f"JSEP answer already set for publisher handle {sender}")
                        # Note: Subscriber offers are handled inside janus_subscribe for now 
                        # to keep it simple, but we could migrate it here.
                    
                    if event.get("janus") == "event":
                        plugindata = event.get("plugindata", {})
                        data = plugindata.get("data", {})
                        
                        # Handle new publishers joining
                        publishers = data.get("publishers", [])
                        for pub in publishers:
                            feed_id = pub.get("id")
                            if feed_id and feed_id not in subscribed_feeds:
                                logger.info(f"New publisher detected: {feed_id}, subscribing...")
                                subscribed_feeds.add(feed_id)
                                asyncio.create_task(janus_subscribe(session, janus_url, session_id, room_id, feed_id, nerfreal, handle_map))
                        
                        # Handle list of publishers after joining
                        if data.get("videoroom") == "joined":
                            publishers = data.get("publishers", [])
                            for pub in publishers:
                                feed_id = pub.get("id")
                                if feed_id and feed_id not in subscribed_feeds:
                                    logger.info(f"Existing publisher detected: {feed_id}, subscribing...")
                                    subscribed_feeds.add(feed_id)
                                    asyncio.create_task(janus_subscribe(session, janus_url, session_id, room_id, feed_id, nerfreal, handle_map))

        except Exception as e:
            logger.error(f"Error in Janus event handler: {e}")
            await asyncio.sleep(1)

async def janus_subscribe(session, janus_url, session_id, room_id, feed_id, nerfreal, handle_map):
    import uuid
    from aiortc import RTCPeerConnection, RTCSessionDescription
    
    # 1. Attach Plugin for Subscriber
    plugin_url = f"{janus_url}/{session_id}"
    async with session.post(plugin_url, json={"janus": "attach", "plugin": "janus.plugin.videoroom", "transaction": str(uuid.uuid4())}) as resp:
        data = await resp.json()
        handle_id = data["data"]["id"]
    
    handle_url = f"{plugin_url}/{handle_id}"
    handle_map[handle_id] = (None, "subscriber") # Temporary entry
    
    # 2. Join as Subscriber
    subscribe_payload = {
        "janus": "message",
        "transaction": str(uuid.uuid4()),
        "body": {
            "request": "join",
            "ptype": "subscriber",
            "room": room_id,
            "feed": feed_id
        }
    }
    
    pc = RTCPeerConnection()
    pcs.add(pc)
    handle_map[handle_id] = (pc, "subscriber")
    
    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            logger.info(f"Subscribed audio track received from feed {feed_id}")
            asyncio.create_task(asr_process_track(track, nerfreal))

    async with session.post(handle_url, json=subscribe_payload) as resp:
        await resp.json()
        # Janus will send an offer via an event handled by janus_event_handler? 
        # Actually, let's keep the wait loop here for now but check handle_map.
    
    # Wait for the offer event (this part is tricky if multiple subscriptions happen)
    # A cleaner way is to have janus_event_handler process it.
    # But for now, we'll keep it simple.
    
    # Wait for the offer event
    while True:
        async with session.get(janus_url + "/" + str(session_id), params={"maxev": 1, "longpoll": "true"}) as resp:
            ev_data = await resp.json()
            if isinstance(ev_data, list): ev_data = ev_data[0]
            
            if ev_data.get("sender") == handle_id and "jsep" in ev_data:
                offer = ev_data["jsep"]
                await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type=offer["type"]))
                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                
                start_payload = {
                    "janus": "message",
                    "transaction": str(uuid.uuid4()),
                    "body": { "request": "start", "room": room_id },
                    "jsep": { "sdp": pc.localDescription.sdp, "type": pc.localDescription.type }
                }
                async with session.post(handle_url, json=start_payload) as resp:
                    await resp.json()
                break
            await asyncio.sleep(0.1)

async def asr_process_track(track, nerfreal):
    # This is where we integrate ASR
    # For now, we'll try to use Azure if configured, otherwise log a warning
    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")
    
    recognizer = None
    if not speech_key or not speech_region:
        logger.warning("Azure Speech credentials not found. Dialogue mode disabled. Audio will only be recorded.")
    else:
        try:
            import azure.cognitiveservices.speech as speechsdk
            
            speech_config = speechsdk.SpeechConfig(subscription=speech_key, region=speech_region)
            speech_config.speech_recognition_language="zh-CN"
            
            # Audio stream from WebRTC to Azure
            # Azure expects PCM 16-bit 16kHz mono
            stream = speechsdk.audio.PushAudioInputStream()
            audio_config = speechsdk.audio.AudioConfig(stream=stream)
            recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
            
            def recognized_cb(evt):
                text = evt.result.text
                if text:
                    logger.info(f"ASR Recognized: {text}")
                    # Call LLM loop via existing human endpoint logic
                    asyncio.run_coroutine_threadsafe(
                        asyncio.get_event_loop().run_in_executor(None, llm_response, text, nerfreal),
                        asyncio.get_event_loop()
                    )

            recognizer.recognized.connect(recognized_cb)
            recognizer.start_continuous_recognition_async()
        except Exception as e:
            logger.error(f"Failed to initialize Azure ASR: {e}")

    try:
        from aiortc.contrib.media import AudioResampler
        resampler = AudioResampler(format="s16", layout="mono", rate=16000)
        
        while True:
            frame = await track.recv()
            resampled_frames = resampler.resample(frame)
            for f in resampled_frames:
                data_ndarray = f.to_ndarray()
                data = data_ndarray.tobytes()
                if recognizer is not None:
                    stream.write(data)
                # Ensure input audio is recorded and processed by internal ASR if needed
                nerfreal.put_audio_frame(data_ndarray)
            
    except Exception as e:
        logger.error(f"ASR processing error: {e}")
##########################################
# os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
# os.environ['MULTIPROCESSING_METHOD'] = 'forkserver'                                                    
if __name__ == '__main__':
    mp.set_start_method('spawn')
    parser = argparse.ArgumentParser()
    
    # audio FPS
    parser.add_argument('--fps', type=int, default=50, help="audio fps,must be 50")
    # sliding window left-middle-right length (unit: 20ms)
    parser.add_argument('-l', type=int, default=10)
    parser.add_argument('-m', type=int, default=8)
    parser.add_argument('-r', type=int, default=10)

    parser.add_argument('--W', type=int, default=450, help="GUI width")
    parser.add_argument('--H', type=int, default=450, help="GUI height")

    #musetalk opt
    parser.add_argument('--avatar_id', type=str, default='avator_1', help="define which avatar in data/avatars")
    #parser.add_argument('--bbox_shift', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=16, help="infer batch")

    parser.add_argument('--customvideo_config', type=str, default='', help="custom action json")

    parser.add_argument('--tts', type=str, default='edgetts', help="tts service type") #xtts gpt-sovits cosyvoice fishtts tencent doubao indextts2 azuretts
    parser.add_argument('--REF_FILE', type=str, default="zh-CN-YunxiaNeural",help="参考文件名或语音模型ID，默认值为 edgetts的语音模型ID zh-CN-YunxiaNeural, 若--tts指定为azuretts, 可以使用Azure语音模型ID, 如zh-CN-XiaoxiaoMultilingualNeural")
    parser.add_argument('--REF_TEXT', type=str, default=None)
    parser.add_argument('--TTS_SERVER', type=str, default='http://127.0.0.1:9880') # http://localhost:9000
    # parser.add_argument('--CHARACTER', type=str, default='test')
    # parser.add_argument('--EMOTION', type=str, default='default')

    parser.add_argument('--model', type=str, default='musetalk') #musetalk wav2lip ultralight

    parser.add_argument('--transport', type=str, default='rtcpush') #webrtc rtcpush virtualcam
    parser.add_argument('--push_url', type=str, default='http://localhost:1985/rtc/v1/whip/?app=live&stream=livestream') #rtmp://localhost/live/livestream

    parser.add_argument('--max_session', type=int, default=1)  #multi session count
    parser.add_argument('--listenport', type=int, default=8010, help="web listen port")

    parser.add_argument('--janus_url', type=str, default=None, help="Janus WebRTC Gateway URL")
    parser.add_argument('--room_id', type=int, default=None, help="Janus Room ID")
    opt = parser.parse_args()
    #app.config.from_object(opt)
    #print(app.config)
    opt.customopt = []
    if opt.customvideo_config!='':
        with open(opt.customvideo_config,'r') as file:
            opt.customopt = json.load(file)

    # if opt.model == 'ernerf':       
    #     from nerfreal import NeRFReal,load_model,load_avatar
    #     model = load_model(opt)
    #     avatar = load_avatar(opt) 
    if opt.model == 'musetalk':
        from musereal import MuseReal,load_model,load_avatar,warm_up
        logger.info(opt)
        model = load_model()
        avatar = load_avatar(opt.avatar_id) 
        warm_up(opt.batch_size,model)      
    elif opt.model == 'wav2lip':
        from lipreal import LipReal,load_model,load_avatar,warm_up
        logger.info(opt)
        model = load_model("./models/wav2lip.pth")
        avatar = load_avatar(opt.avatar_id)
        warm_up(opt.batch_size,model,256)
    elif opt.model == 'ultralight':
        from lightreal import LightReal,load_model,load_avatar,warm_up
        logger.info(opt)
        model = load_model(opt)
        avatar = load_avatar(opt.avatar_id)
        warm_up(opt.batch_size,avatar,160)

    # if opt.transport=='rtmp':
    #     thread_quit = Event()
    #     nerfreals[0] = build_nerfreal(0)
    #     rendthrd = Thread(target=nerfreals[0].render,args=(thread_quit,))
    #     rendthrd.start()
    if opt.transport=='virtualcam':
        thread_quit = Event()
        nerfreals[0] = build_nerfreal(0)
        rendthrd = Thread(target=nerfreals[0].render,args=(thread_quit,))
        rendthrd.start()

    #############################################################################
    appasync = web.Application(client_max_size=1024**2*100)
    appasync.on_shutdown.append(on_shutdown)
    appasync.router.add_post("/offer", offer)
    appasync.router.add_post("/human", human)
    appasync.router.add_post("/humanaudio", humanaudio)
    appasync.router.add_post("/set_audiotype", set_audiotype)
    appasync.router.add_post("/record", record)
    appasync.router.add_post("/interrupt_talk", interrupt_talk)
    appasync.router.add_post("/is_speaking", is_speaking)
    appasync.router.add_post("/playback_record", playback_record)
    appasync.router.add_static('/',path='web')

    # Configure default CORS settings.
    cors = aiohttp_cors.setup(appasync, defaults={
            "*": aiohttp_cors.ResourceOptions(
                allow_credentials=True,
                expose_headers="*",
                allow_headers="*",
            )
        })
    # Configure CORS on all routes.
    for route in list(appasync.router.routes()):
        cors.add(route)

    pagename='webrtcapi.html'
    if opt.transport=='rtmp':
        pagename='echoapi.html'
    elif opt.transport=='rtcpush':
        pagename='rtcpushapi.html'
    logger.info('start http server; http://<serverip>:'+str(opt.listenport)+'/'+pagename)
    logger.info('如果使用webrtc，推荐访问webrtc集成前端: http://<serverip>:'+str(opt.listenport)+'/dashboard.html')
    def run_server(runner):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, '0.0.0.0', opt.listenport)
        loop.run_until_complete(site.start())
        if opt.transport=='rtcpush':
            for k in range(opt.max_session):
                push_url = opt.push_url
                if k!=0:
                    push_url = opt.push_url+str(k)
                loop.run_until_complete(run(push_url,k))
        if opt.janus_url and opt.room_id:
            loop.create_task(start_janus_push(opt.janus_url, opt.room_id, 0))
        loop.run_forever()    
    #Thread(target=run_server, args=(web.AppRunner(appasync),)).start()
    run_server(web.AppRunner(appasync))

    #app.on_shutdown.append(on_shutdown)
    #app.router.add_post("/offer", offer)

    # print('start websocket server')
    # server = pywsgi.WSGIServer(('0.0.0.0', 8000), app, handler_class=WebSocketHandler)
    # server.serve_forever()
    
    
