# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2027-01-01

### Changed
- A light turned on at a chosen level keeps it until it is turned off or the next clear time. A
  plain turn-on still goes to the scheduled level.
- A light that comes back from an outage at a different level goes to the scheduled level, or back
  to its held level if it had a manual override.
- A level set by hand at night, after the evening ramp, resets at the next clear time.
- A light dimmed below night level joins the morning ramp instead of being held out of it.
- Only a solid color or an effect is a color override. Another white temperature never is: the
  next color update sets it back. The "Color override threshold" setting is gone.

### Fixed
- A light that stops reporting, or ignores commands without an error, no longer gets a false
  override.
- Commands that fail or get no answer are retried, and no longer look like a manual change.
- One unresponsive light no longer holds up the rest of its group or stops the group's schedule.
- Bulbs that cannot reach the night color temperature no longer get a false color override.
- Overrides that expire while a light is offline are cleared when it comes back.
- Reloading the integration during a ramp no longer leaves the old schedule running.

## [0.1.0] - 2025-11-21

### Added
- **Initial release** of Smart Circadian Lighting integration
- **Natural circadian rhythm simulation** with automatic brightness and color temperature adjustments
- **Flexible scheduling** with sunrise/sunset-based or fixed time transitions
- **Smart manual override detection** that respects user preferences
- **Device-aware behavior** with special handling for Kasa dimmers and standard lights
- **Comprehensive color temperature support** with customizable day/night temperatures
- **Smooth transitions** between lighting states with configurable duration
- **Post-transition verification** to ensure lights reach exact target values
- **Extensive test suite** with 129+ automated tests
- **HACS compatibility** for easy installation through Home Assistant Community Store

### Features
- **Brightness Control**: Automatic adjustment between day (100%) and night (10%) brightness levels
- **Color Temperature**: Support for 1500K-6500K range with smooth transitions
- **Transition Timing**: Configurable morning/evening transition periods
- **Override Management**: Intelligent detection and automatic expiration of manual adjustments
- **Light Compatibility**: Works with any Home Assistant light entity
- **Kasa Integration**: Enhanced support for Kasa smart dimmers with offline brightness control

### Technical
- **Robust state management** with persistence across restarts
- **Performance optimized** with entity registry caching and rate-limited logging
- **Error resilient** with retry logic and graceful degradation
- **Type-safe** with comprehensive type hints
- **Well-tested** with high test coverage and integration tests

### Documentation
- **Complete README** with installation and configuration instructions
- **Contributing guidelines** for developers
- **Development setup** with modern Python tooling (ruff, black, mypy)
- **License information** (Creative Commons Attribution-NonCommercial 4.0)

---

## Development Notes

This is the initial release of Smart Circadian Lighting. The integration has been thoroughly tested and is production-ready.

### Known Limitations
- Color temperature transitions require compatible light bulbs
- Some device-specific transition behaviors may vary
- Advanced scheduling features may require sun integration setup

### Future Plans
- Progressive configuration UI improvements
- Additional light brand integrations
- Enhanced automation and scene support
- Performance optimizations for large installations

---

**Full Changelog**: [View on GitHub](https://github.com/pslawinski/smart_circadian_lighting/compare/v0.1.0...HEAD)