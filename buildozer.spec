[app]
title = Crypto ML Lab
package.name = cryptomllab
package.domain = org.cryptolab
source.dir = .
source.include_exts = py
version = 22.0

# python-for-android builds each of these; numpy/pandas are the slow ones
requirements = python3,kivy==2.3.0,requests,urllib3,certifi,idna,charset-normalizer,numpy,pandas,python-dateutil,pytz,six

orientation = portrait
fullscreen = 0

android.permissions = INTERNET
android.api = 33
android.minapi = 24
android.ndk = 25b
android.archs = arm64-v8a
android.accept_sdk_license = True
android.allow_backup = False

[buildozer]
log_level = 2
warn_on_root = 0
