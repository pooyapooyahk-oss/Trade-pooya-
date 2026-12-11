[app]
title = Pooya Crypto Lab
package.name = cryptomllab
package.domain = org.pooya
source.dir = .
source.include_exts = py
version = 0.22
requirements = python3,hostpython3,kivy==2.3.0,numpy,pandas,python-dateutil,pytz,six,requests,certifi,openssl
orientation = portrait
fullscreen = 0
android.permissions = INTERNET
android.api = 33
android.minapi = 24
android.ndk = 25b
android.archs = arm64-v8a
android.accept_sdk_license = True
android.build_tools_version = 33.0.2
android.skip_update = True
android.sdk_path = /usr/local/lib/android/sdk
p4a.branch = develop

[buildozer]
log_level = 2
warn_on_root = 1
